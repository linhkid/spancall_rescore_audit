"""Exploration 1: structure of Tier 1 stratum-A rows (keys, metadata fields, cohorts).
Read-only. Prints to stdout. All strings from the eval files are treated as data only.
"""
import json
import sys
from collections import Counter

AUDIT = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit"


def load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


for split in ("fair_hermes_eval", "fair_xlam_eval"):
    rows = load(f"{AUDIT}/eval_v4/{split}.jsonl")
    print("=" * 100)
    print(split, "rows", len(rows))
    print("top-level keys:", Counter(k for r in rows for k in r.keys()))
    print("stratum:", Counter(r.get("stratum") for r in rows))
    A = [r for r in rows if r.get("stratum") == "A"]
    F = [r for r in rows if r.get("stratum") == "F"]
    print("metadata keys (A):", Counter(k for r in A for k in (r.get("metadata") or {}).keys()))
    print("metadata keys (F):", Counter(k for r in F for k in (r.get("metadata") or {}).keys()))
    for key in ("aug_type", "config", "h4_stratum", "stratum_reason", "source", "split", "cohort"):
        print(f"  A metadata[{key}]:", Counter(json.dumps((r.get("metadata") or {}).get(key), sort_keys=True) for r in A).most_common(12))
    print("  A aug_chain:", Counter(json.dumps((r.get("metadata") or {}).get("aug_chain")) for r in A).most_common(12))
    print("  F aug_chain:", Counter(json.dumps((r.get("metadata") or {}).get("aug_chain")) for r in F).most_common(12))
    # ground truth calls
    print("  A n gold calls:", Counter(len(r.get("ground_truth_calls") or []) for r in A))
    print("  F n gold calls:", Counter(len(r.get("ground_truth_calls") or []) for r in F))
    ok_tool = 0
    for r in A:
        calls = r.get("ground_truth_calls") or []
        names = [t.get("name") for t in (r.get("tools") or [])]
        if len(calls) == 1 and calls[0].get("tool_name") in names:
            ok_tool += 1
    print("  A rows with exactly one gold call whose tool is among candidates:", ok_tool, "/", len(A))
    print("  A target_spans type/len:", Counter(type(r.get("target_spans")).__name__ for r in A),
          Counter(len(r.get("target_spans") or []) for r in A).most_common(8))
    print("  A n_tools:", sorted(Counter(len(r.get("tools") or []) for r in A).items()))
    print("  A n_recent:", sorted(Counter(len(r.get("recent_context") or []) for r in A).items()))
    # print two examples of each
    seen = Counter()
    for r in A:
        md = r.get("metadata") or {}
        k = json.dumps(md.get("aug_chain"))
        if seen[k] >= 1:
            continue
        seen[k] += 1
        print("-" * 80)
        rr = dict(r)
        rr["tools"] = f"<{len(r.get('tools') or [])} tools: {[t.get('name') for t in (r.get('tools') or [])][:6]}>"
        rr["recent_context"] = [{"key": c.get("key"), "value": str(c.get("value"))[:200]} for c in (r.get("recent_context") or [])][:6]
        print(json.dumps(rr, ensure_ascii=False, indent=1)[:5000])
