"""Own loader for the critic's checks. Builds per-row records from the stored
predictions and the gold files only (definitions as given in the task)."""
import json, re, sys, os, pickle
import numpy as np
REPO = "/Users/linhnguyen/Documents/Work/Research/spancall_all/spancall"
AUD = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit"
OUT = AUD + "/out/verify_critic"
sys.path.insert(0, REPO)
from spancall.eval.toolcall.evaluator import payload_equal, _deep_equal
from spancall.eval.llm_parity import load_samples
from spancall.eval.hybrid_fill import is_complex_tool, find_tool_schema
from spancall.lean.eval_p1 import classify_sample_complexity, classify_eval_cohort

SC = {"ub": "spancall_v4_ultrabert_32k", "mb": "spancall_v4_modernbert_8k"}
LLM = {"gemma_nr": "google-gemma-4-26b-a4b-it-noreasoning", "gemma_r": "google-gemma-4-26b-a4b-it-reasoning",
       "gptoss_low": "openai-gpt-oss-120b-low-reasoning", "gptoss_r": "openai-gpt-oss-120b-reasoning",
       "qwen_nr": "qwen4-35b-a3b-noreasoning", "qwen_r": "qwen4-35b-a3b-reasoning"}
LL = list(LLM)

def kind(sid, md):
    chain = md.get("aug_chain") or []
    if isinstance(chain, str): chain = [chain]
    tags = set(chain) | {md.get("aug_type")}
    if "adversarial_r7" in tags or "::r7" in sid: return "r7"
    if "swap_f" in tags or "::swap_" in sid: return "swap"
    if "paraphrase_f" in tags or sid.endswith("::case"): return "case"
    if "shuffle_f" in tags: return "shuffle"
    return "natural"

TC = re.compile(r"<tool_call>(.*?)</tool_call>", re.S | re.I)
def ctx_calls(row):
    out = []
    for r in row.get("recent_context") or []:
        k = str(r.get("key", ""))
        if not k.startswith("reply_"): continue
        for m in TC.finditer(str(r.get("value", ""))):
            t = m.group(1).strip()
            obj = None
            for f in (json.loads, lambda s: __import__("ast").literal_eval(s)):
                try:
                    obj = f(t); break
                except Exception: pass
            if isinstance(obj, dict):
                a = obj.get("arguments")
                if isinstance(a, str):
                    try: a = json.loads(a)
                    except Exception: pass
                out.append((k, obj.get("name"), a if a is not None else {}))
    return out

def jl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]

def swapped_gold(sid, args):
    s = sid.split("::swap_")[-1]
    ks = list(args)
    c = [(a, b) for a in ks for b in ks if a != b and s == f"{a}_{b}"]
    if not c: return None, None
    a, b = c[0]
    g = dict(args); g[a], g[b] = args[b], args[a]
    return (a, b), g

def build(split, llms=True):
    samples, raw = load_samples(f"{AUD}/eval_v4/{split}.jsonl")
    sc = {k: jl(f"{REPO}/results/v4_eval/{d}/preds_{split}_twostep.jsonl") for k, d in SC.items()}
    ll = {k: {r["sample_id"]: r for r in jl(f"{REPO}/results/v4_eval/llm/{d}/{split}_preds.jsonl")} for k, d in LLM.items()} if llms else {}
    for v in sc.values():
        assert len(v) == len(raw)
    rows = []
    for i, (s, r) in enumerate(zip(samples, raw)):
        g = r["ground_truth_calls"][0] if r.get("ground_truth_calls") else None
        gt, ga = (g["tool_name"], g["arguments"] or {}) if g else (None, None)
        sch = find_tool_schema(s, gt)
        sid = r["sample_id"]
        cc = ctx_calls(r)
        rec = dict(i=i, sid=sid, src="::".join(sid.split("::")[:2]), stratum=r["stratum"], kind=kind(sid, r.get("metadata") or {}),
                   config=(r.get("metadata") or {}).get("config"), n_tools=len(r["tools"]), utt=r["utterance"], ctx=r.get("recent_context") or [],
                   has_ctx=bool(r.get("recent_context")), leaked=any(n == gt and _deep_equal(a, ga) for _, n, a in cc), calls=cc,
                   cx=classify_sample_complexity(r), cohort=classify_eval_cohort(r), gt=gt, ga=ga, raw_tools=r["tools"])
        rec["clean"] = rec["stratum"] == "F" and rec["kind"] != "swap" and not rec["leaked"]
        rec["pair"], rec["gs"] = swapped_gold(sid, ga) if rec["kind"] == "swap" else (None, None)
        rec["sys"] = {}
        for k in list(SC) + (LL if llms else []):
            p = sc[k][i] if k in SC else ll[k].get(sid)
            if k in SC: assert p["sample_id"] == sid, (split, i)
            if p is None: p = {"hit": False, "payload": None}
            tool, pay, hit = p.get("tool_name"), p.get("payload"), bool(p.get("hit"))
            eq = payload_equal(ga, pay, sch) and tool == gt
            d = dict(hit=hit, tool=tool, pay=pay, corr=bool(eq), ok=bool(hit and eq), reason=p.get("abstain_reason"),
                     lat=p.get("latency_ms"))
            if rec["gs"] is not None:
                d["ok_s"] = bool(hit and tool == gt and payload_equal(rec["gs"], pay, sch))
            # parameter counts, paper definition
            sp = pay if hit and isinstance(pay, dict) else None
            d["np"] = len(sp) if sp else 0
            d["nc"] = sum(1 for kk, v in (ga or {}).items() if sp and tool == gt and kk in sp and _deep_equal(sp[kk], v))
            if k in SC:
                d["conf"], d["margin"] = p.get("confidence"), p.get("joint_margin")
                d["gate"] = is_complex_tool(find_tool_schema(s, tool))
                d["partial"] = p.get("payload_partial")
            else:
                f = p.get("features") or {}
                d["tin"], d["tout"] = f.get("prompt_tokens") or 0, f.get("completion_tokens") or 0
            rec["sys"][k] = d
        rec["ng"] = len(ga or {})
        rows.append(rec)
    return rows

def cached(split, llms=True):
    p = f"{OUT}/cache_{split}.pkl"
    if os.path.exists(p): return pickle.load(open(p, "rb"))
    r = build(split, llms); pickle.dump(r, open(p, "wb")); return r

def boot(diff, src, n=10000, seed=0):
    """Percentile interval of the mean difference, resampling source examples."""
    diff = np.asarray(diff, float)
    u, inv = np.unique(np.asarray(src), return_inverse=True)
    s = np.bincount(inv, weights=diff); c = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed); m = len(u); out = np.empty(n)
    for a in range(0, n, 500):
        ix = rng.integers(0, m, size=(min(500, n - a), m))
        out[a:a + len(ix)] = s[ix].sum(1) / c[ix].sum(1)
    return 100 * diff.mean(), 100 * np.percentile(out, 2.5), 100 * np.percentile(out, 97.5)
