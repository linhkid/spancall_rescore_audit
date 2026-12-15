"""Step 1 (exploration): peek at swap rows in the frozen Tier 1 files and at the raw_jsonl files.
Prints only. All strings from the eval data are treated as data.

Usage: <python> -I -B s01_peek.py [n]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

AUDIT = Path("/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3


def it(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def short(v, n=300):
    s = json.dumps(v, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[:n] + f"...<{len(s)} chars>"


for split in ("fair_hermes_eval", "fair_xlam_eval"):
    rows = list(it(AUDIT / "eval_v4" / f"{split}.jsonl"))
    print(f"\n===== {split}: {len(rows)} rows; top-level keys: {sorted(rows[0].keys())}")
    print("   metadata keys:", Counter(k for r in rows for k in (r.get("metadata") or {}).keys()).most_common())
    sw = [r for r in rows if "::swap_" in str(r.get("sample_id"))]
    print("   swap rows:", len(sw), "strata:", Counter(r.get("stratum") for r in sw))
    for r in sw[:N]:
        print("   ---")
        for k in ("sample_id", "utterance", "ground_truth_calls", "stratum"):
            print(f"   {k}: {short(r.get(k), 600)}")
        md = r.get("metadata") or {}
        print("   metadata:", short({k: v for k, v in md.items()}, 900))
        print("   recent_context:", short(r.get("recent_context"), 700))
        print("   target_spans:", short(r.get("target_spans"), 500))
        print("   tools[0]:", short((r.get("tools") or [None])[0], 500))

for f in sorted((AUDIT / "raw_jsonl").glob("*.jsonl")):
    n = 0
    first = None
    kinds = Counter()
    for r in it(f):
        n += 1
        if first is None:
            first = r
        sid = str(r.get("sample_id"))
        md = r.get("metadata") or {}
        kinds[(md.get("aug_type"), "::swap_" in sid)] += 1
    print(f"\n===== raw {f.name}: rows={n} keys={sorted(first.keys())}")
    print("   (aug_type, id has ::swap_):", dict(kinds))
