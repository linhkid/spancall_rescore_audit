"""Exploration only: look at the structure of the frozen eval file and the per-row table.
Nothing from the data is executed; strings are printed truncated.
Usage: <python> -I -B 00_peek.py
"""
import json
import sys
from collections import Counter

AUDIT = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit"


def trunc(s, n=300):
    s = str(s)
    return s if len(s) <= n else s[:n] + f"...[+{len(s)-n}]"


rows = [json.loads(l) for l in open(f"{AUDIT}/eval_v4/fair_hermes_eval.jsonl", encoding="utf-8")]
print("rows", len(rows))
print("keys", sorted(rows[0].keys()))
print("strata", Counter(r["stratum"] for r in rows))
print("config x stratum", Counter((r["metadata"].get("config"), r["stratum"]) for r in rows))
print("metadata keys", Counter(k for r in rows for k in (r.get("metadata") or {}).keys()))
print("n_recent>0 by stratum", Counter((r["stratum"], len(r.get("recent_context") or []) > 0) for r in rows))
print("recent keys prefixes", Counter(str(c.get("key")).split("_")[0] for r in rows for c in (r.get("recent_context") or [])))
print("recent sources", Counter(str(c.get("source")) for r in rows for c in (r.get("recent_context") or [])))
print("n gt calls", Counter(len(r.get("ground_truth_calls") or []) for r in rows))

# one multi-turn example, fully shown but truncated
for r in rows:
    if r["stratum"] == "F" and len(r.get("recent_context") or []) >= 4:
        print("\n--- example", r["sample_id"])
        print("utterance:", trunc(r["utterance"], 500))
        print("gold:", trunc(json.dumps(r["ground_truth_calls"]), 500))
        for c in r["recent_context"]:
            print("  ctx", c.get("key"), "|", trunc(c.get("value"), 400))
        print("metadata:", trunc(json.dumps(r["metadata"]), 800))
        print("tools:", trunc(json.dumps(r["tools"]), 600))
        print("target_spans:", trunc(json.dumps(r.get("target_spans")), 400))
        break

t1 = [json.loads(l) for l in open(f"{AUDIT}/out/tier1_rows.jsonl", encoding="utf-8")]
print("\ntier1 rows", len(t1))
h = [r for r in t1 if r["corpus"] == "hermes"]
print("hermes", len(h), Counter(r["stratum"] for r in h))
hf = [r for r in h if r["stratum"] == "F"]
print("F: n_recent>0", sum(r["n_recent"] > 0 for r in hf), "ctx_has_gold_call", sum(r["ctx_has_gold_call"] for r in hf))
print("F: kind", Counter(r["kind"] for r in hf))
print("F: config", Counter(r["config"] for r in hf))
print("F: config x leaked", Counter((r["config"], r["ctx_has_gold_call"]) for r in hf))
print("F: kind x leaked", Counter((r["kind"], r["ctx_has_gold_call"]) for r in hf))
print("sys keys", list(h[0]["sys"].keys()))
print("ub rec", trunc(json.dumps(h[0]["sys"]["ub"]), 600))
print("gemma rec", trunc(json.dumps(h[0]["sys"]["gemma_nr"]), 600))
