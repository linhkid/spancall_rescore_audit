"""Independent re-implementation of the corrected Tier 1 scoring (key: core).

Written from the task definitions only. Nothing is imported from
rescore_audit/scripts/. The repository supplies payload_equal, the loader,
is_complex_tool / find_tool_schema and classify_sample_complexity.
"""
import sys, json, re, collections

REPO = "/Users/linhnguyen/Documents/Work/Research/spancall_all/spancall"
sys.path.insert(0, REPO)
import numpy as np
from spancall.eval.toolcall.evaluator import payload_equal, _deep_equal
from spancall.eval.llm_parity import load_samples
from spancall.eval.hybrid_fill import is_complex_tool, find_tool_schema
from spancall.lean.eval_p1 import classify_sample_complexity

EVAL = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/eval_v4/"
RES = REPO + "/results/v4_eval/"
OUT = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/out/verify_core/"
SPLIT = {"hermes": "fair_hermes_eval", "xlam": "fair_xlam_eval"}
BB = {"ub": "spancall_v4_ultrabert_32k", "mb": "spancall_v4_modernbert_8k"}
LLMS = [
    "google-gemma-4-26b-a4b-it-noreasoning",
    "google-gemma-4-26b-a4b-it-reasoning",
    "openai-gpt-oss-120b-low-reasoning",
    "openai-gpt-oss-120b-reasoning",
    "qwen4-35b-a3b-noreasoning",
    "qwen4-35b-a3b-reasoning",
]
SHORT = {
    "google-gemma-4-26b-a4b-it-noreasoning": "gemma-nr",
    "google-gemma-4-26b-a4b-it-reasoning": "gemma-r",
    "openai-gpt-oss-120b-low-reasoning": "gptoss-low",
    "openai-gpt-oss-120b-reasoning": "gptoss-r",
    "qwen4-35b-a3b-noreasoning": "qwen-nr",
    "qwen4-35b-a3b-reasoning": "qwen-r",
}
CORPORA = ["hermes", "xlam"]
TC = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


def jsonl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def kind_of(raw):
    sid = raw["sample_id"]
    md = raw.get("metadata") or {}
    tags = set(md.get("aug_chain") or [])
    if md.get("aug_type"):
        tags.add(md["aug_type"])
    if "adversarial_r7" in tags or "::r7" in sid:
        return "r7"
    if "swap_f" in tags or "::swap_" in sid:
        return "swap"
    if "paraphrase_f" in tags or sid.endswith("::case"):
        return "case"
    if "shuffle_f" in tags:
        return "shuffle"
    return "natural"


def context_calls(raw):
    out = []
    for c in raw.get("recent_context") or []:
        if not str(c.get("key", "")).startswith("reply_"):
            continue
        for b in TC.findall(str(c.get("value"))):
            try:
                o = json.loads(b.strip())
            except Exception:
                o = None
            if isinstance(o, dict):
                out.append((c["key"], o.get("name"), o.get("arguments")))
    return out


def swapped_args(sid, args):
    """Exchange the values of the two parameters named in ::swap_<a>_<b>."""
    tail = sid.split("::swap_", 1)[1]
    cands = [(a, b) for a in args for b in args if a != b and tail == a + "_" + b]
    if len(cands) != 1:
        return None, cands
    a, b = cands[0]
    new = dict(args)
    new[a], new[b] = args[b], args[a]
    return new, cands


def match(gold_args, gold_tool, schema, pred, eq=payload_equal):
    """Official correctness: payload equals gold AND tool matches (no hit needed)."""
    if pred is None:
        return False
    return bool(pred.get("tool_name") == gold_tool and eq(gold_args, pred.get("payload"), schema))


class Corpus:
    def __init__(self, name):
        self.name = name
        samples, raw = load_samples(EVAL + SPLIT[name] + ".jsonl")
        self.f_idx = [i for i, r in enumerate(raw) if r["stratum"] == "F"]
        self.all_raw, self.all_samples = raw, samples
        self.raw = [raw[i] for i in self.f_idx]
        self.samples = [samples[i] for i in self.f_idx]
        self.n = len(self.raw)
        self.sid = [r["sample_id"] for r in self.raw]
        self.cluster = ["::".join(s.split("::")[:2]) for s in self.sid]
        self.kind = np.array([kind_of(r) for r in self.raw])
        self.gold_tool = [r["ground_truth_calls"][0]["tool_name"] for r in self.raw]
        self.gold = [r["ground_truth_calls"][0]["arguments"] for r in self.raw]
        self.schema = [find_tool_schema(s, t) for s, t in zip(self.samples, self.gold_tool)]
        assert all(x is not None for x in self.schema), "gold tool missing from the tool list"
        self.cx = np.array([classify_sample_complexity(r) for r in self.raw])
        # leak, three strictness levels
        self.ctx_calls = [context_calls(r) for r in self.raw]
        self.leak = np.array([
            any(n == t and isinstance(a, dict) and payload_equal(g, a, sc) for _, n, a in cc)
            for cc, t, g, sc in zip(self.ctx_calls, self.gold_tool, self.gold, self.schema)])
        self.leak_strict = np.array([
            any(n == t and a == g for _, n, a in cc)
            for cc, t, g in zip(self.ctx_calls, self.gold_tool, self.gold)])
        self.ctx_has_gold_tool = np.array([
            any(n == t for _, n, a in cc) for cc, t in zip(self.ctx_calls, self.gold_tool)])
        self.swap = self.kind == "swap"
        self.clean = ~self.swap & ~self.leak
        self.gold_swapped = []
        self.swap_fail = []
        for s, g, k in zip(self.sid, self.gold, self.kind):
            if k == "swap":
                g2, c = swapped_args(s, g)
                if g2 is None:
                    self.swap_fail.append((s, list(g), c))
                self.gold_swapped.append(g2)
            else:
                self.gold_swapped.append(None)
        # predictions aligned to the F rows
        self.pred = {}
        for b, d in BB.items():
            P = jsonl(RES + d + "/preds_" + SPLIT[name] + "_twostep.jsonl")
            assert len(P) == len(raw) and all(p["sample_id"] == r["sample_id"] for p, r in zip(P, raw))
            self.pred[b] = [P[i] for i in self.f_idx]
            self.pred[b + "_all"] = P
        for m in LLMS:
            L = {p["sample_id"]: p for p in jsonl(RES + "llm/" + m + "/" + SPLIT[name] + "_preds.jsonl")}
            self.pred[m] = [L[s] for s in self.sid]
            self.pred[m + "_all"] = [L[r["sample_id"]] for r in raw]
        self.systems = list(BB) + LLMS
        self.hit = {m: np.array([bool(p["hit"]) for p in self.pred[m]]) for m in self.systems}
        self.off = {m: self.score(m) for m in self.systems}
        self.com = {m: self.off[m] & self.hit[m] for m in self.systems}
        # does SpanCall's predicted tool have array/object parameters?
        self.ptool_cx = {b: np.array([is_complex_tool(find_tool_schema(s, p.get("tool_name")))
                                      for s, p in zip(self.samples, self.pred[b])]) for b in BB}
        self.tok = {m: np.array([(p["features"]["prompt_tokens"] or 0) + (p["features"]["completion_tokens"] or 0)
                                 for p in self.pred[m]], float) for m in LLMS}

    def score(self, m, gold=None, eq=payload_equal):
        gold = gold if gold is not None else self.gold
        return np.array([match(g, t, sc, p, eq) for g, t, sc, p in
                         zip(gold, self.gold_tool, self.schema, self.pred[m])])

    def to_llm(self, b, schema_rule):
        """Rows the LLM answers under Router (False) or Router+Schema (True)."""
        r = ~self.hit[b]
        return (r | self.ptool_cx[b]) if schema_rule else r


def boot_weights(clusters, mask, B, rng):
    """Multinomial cluster-resampling weights. Returns the row->cluster map and weights [B, n_clusters]."""
    idx = np.flatnonzero(mask)
    names = sorted({clusters[i] for i in idx})
    pos = {c: j for j, c in enumerate(names)}
    row_c = np.array([pos[clusters[i]] for i in idx])
    k = len(names)
    W = rng.multinomial(k, np.full(k, 1.0 / k), size=B).astype(np.int32)
    return idx, row_c, k, W


def boot_mean(vals, idx, row_c, k, W):
    """Bootstrap distribution of the row mean of vals[idx] under cluster weights W."""
    s = np.bincount(row_c, weights=np.asarray(vals, float)[idx], minlength=k)
    n = np.bincount(row_c, minlength=k).astype(float)
    return (W @ s) / (W @ n)


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)
