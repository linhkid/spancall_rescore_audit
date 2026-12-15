"""Independent helpers for the tier2_fixes verification (written from the task definitions only)."""
import ast
import json
import os
import re
import sys

import numpy as np

ROOT = "/Users/linhnguyen/Documents/Work/Research/spancall_all"
REPO = ROOT + "/spancall"
sys.path.insert(0, REPO)

from spancall.eval.toolcall.evaluator import payload_equal, _deep_equal, ToolCallEvaluator  # noqa: E402,F401
from spancall.eval.llm_parity import load_samples  # noqa: E402
from spancall.eval.hybrid_fill import is_complex_tool, find_tool_schema  # noqa: E402,F401
from spancall.lean.eval_p1 import classify_sample_complexity, classify_eval_cohort  # noqa: E402,F401
from spancall.infer.cast import StrictTypeCaster, SchemaValidator  # noqa: E402,F401

EVAL = ROOT + "/rescore_audit/eval_v4"
RAW = ROOT + "/rescore_audit/raw_jsonl"
OUT = ROOT + "/rescore_audit/out/verify_tier2_fixes"
PRED = {
    "ub": REPO + "/results/v4_eval/spancall_v4_ultrabert_32k/preds_%s_twostep.jsonl",
    "mb": REPO + "/results/v4_eval/spancall_v4_modernbert_8k/preds_%s_twostep.jsonl",
}
T1 = ["fair_hermes_eval", "fair_xlam_eval"]
T2 = [
    "full_hermes_eval", "full_xlam_eval",
    "full_hermes_test_ood_schema", "full_xlam_test_ood_schema",
    "full_hermes_test_ood_para", "full_xlam_test_ood_para",
]
TC = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def kind_of(row):
    m = row.get("metadata") or {}
    chain = list(m.get("aug_chain") or [])
    t = m.get("aug_type")
    sid = row["sample_id"]
    has = lambda x: x in chain or t == x
    if has("adversarial_r7") or "::r7" in sid:
        return "r7"
    if has("swap_f") or "::swap_" in sid:
        return "swap"
    if has("paraphrase_f") or sid.endswith("::case"):
        return "case"
    if has("shuffle_f"):
        return "shuffle"
    return "natural"


def parse_block(txt):
    """Parse the inside of a <tool_call> block; returns a list of (name, args) and an ok flag."""
    t = txt.strip()
    obj = None
    for f in (json.loads, ast.literal_eval):
        try:
            obj = f(t)
            break
        except Exception:
            continue
    if obj is None:
        return [], False
    objs = obj if isinstance(obj, list) else [obj]
    out = []
    for o in objs:
        if not isinstance(o, dict):
            continue
        name = o.get("name") or o.get("tool_name")
        args = o.get("arguments", o.get("parameters"))
        if isinstance(args, str):
            for f in (json.loads, ast.literal_eval):
                try:
                    args = f(args)
                    break
                except Exception:
                    continue
        out.append((name, args))
    return out, True


def leak_flags(row, schema):
    """Leak under three equality notions: strict ==, _deep_equal, payload_equal(schema)."""
    g = row["ground_truth_calls"][0]
    strict = deep = pay = False
    n_blocks = n_bad = 0
    for c in row.get("recent_context") or []:
        if not str(c.get("key", "")).startswith("reply_"):
            continue
        for blk in TC.findall(str(c.get("value") or "")):
            n_blocks += 1
            calls, ok = parse_block(blk)
            if not ok:
                n_bad += 1
            for name, args in calls:
                if name != g["tool_name"]:
                    continue
                a = args if isinstance(args, dict) else ({} if args is None else args)
                if a == g["arguments"]:
                    strict = True
                if _deep_equal(g["arguments"], a):
                    deep = True
                if payload_equal(g["arguments"], a, schema):
                    pay = True
    return strict, deep, pay, n_blocks, n_bad


def cluster_of(sid):
    return "::".join(sid.split("::")[:2])


def build(split):
    """Per-row table for one split, both backbones joined by position (alignment asserted)."""
    samples, raw = load_samples(f"{EVAL}/{split}.jsonl")
    preds = {b: read_jsonl(PRED[b] % split) for b in PRED}
    for b in preds:
        assert len(preds[b]) == len(raw), (split, b)
        for i, (p, r) in enumerate(zip(preds[b], raw)):
            assert p["sample_id"] == r["sample_id"] and p["stratum"] == r["stratum"], (split, b, i)
    rows = []
    for i, (s, r) in enumerate(zip(samples, raw)):
        g = r["ground_truth_calls"][0]
        schema = find_tool_schema(s, g["tool_name"])
        st, dp, py, nb, bad = leak_flags(r, schema)
        kind = kind_of(r)
        d = dict(
            i=i, sid=r["sample_id"], stratum=r["stratum"], kind=kind, cluster=cluster_of(r["sample_id"]),
            cx=classify_sample_complexity(r), gold_tool=g["tool_name"], gold=g["arguments"],
            has_schema=schema is not None, leak_strict=st, leak_deep=dp, leak_pay=py, n_tc=nb, n_tc_bad=bad,
            cohort=classify_eval_cohort(r), config=(r["metadata"] or {}).get("config"),
        )
        d["leaked"] = dp
        d["clean"] = r["stratum"] == "F" and kind != "swap" and not dp
        for b in preds:
            p = preds[b][i]
            off = p.get("tool_name") == g["tool_name"] and payload_equal(g["arguments"], p.get("payload"), schema)
            d[b + "_off"] = bool(off)
            d[b + "_hit"] = bool(p["hit"])
            d[b + "_com"] = bool(off and p["hit"])
            d[b + "_tool"] = p.get("tool_name")
            d[b + "_reason"] = p.get("abstain_reason")
            d[b + "_jm"] = p.get("joint_margin")
        rows.append(d)
    return samples, raw, preds, rows


def wstat(rows, key):
    n = len(rows)
    k = sum(1 for r in rows if r[key])
    return k, n, (k / n if n else float("nan"))


def boot_matrix(rows, key, rng, B=10000, cl="cluster", chunk=500):
    """Cluster bootstrap distribution of mean(key): resample clusters with replacement."""
    idx = {}
    for r in rows:
        idx.setdefault(r[cl], len(idx))
    m = len(idx)
    num = np.zeros(m)
    den = np.zeros(m)
    for r in rows:
        j = idx[r[cl]]
        den[j] += 1
        num[j] += bool(r[key])
    out = np.empty(B)
    p = np.full(m, 1.0 / m)
    for a in range(0, B, chunk):
        w = rng.multinomial(m, p, size=min(chunk, B - a))
        out[a:a + len(w)] = (w @ num) / (w @ den)
    return out


def ci(x):
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def dump(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{name}", "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
