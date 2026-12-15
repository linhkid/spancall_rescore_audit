"""Peek at the per-row table: structure only (no strings from the data are executed)."""
import json, sys
from collections import Counter
P = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/out/tier1_rows.jsonl"
rows = [json.loads(l) for l in open(P, encoding="utf-8")]
print("rows", len(rows))
r = rows[0]
print("top keys:", sorted(r.keys()))
for k, v in r.items():
    if k == "sys":
        continue
    s = json.dumps(v, ensure_ascii=False)
    print(f"  {k}: {s[:160]}")
for name, rec in r["sys"].items():
    print(name, {k: (str(v)[:60]) for k, v in rec.items()})
try:
    import pandas
    print("pandas", pandas.__version__)
except Exception as e:
    print("no pandas", e)
import numpy
print("numpy", numpy.__version__)
print(Counter((r["corpus"], r["stratum"]) for r in rows))
print(Counter((r["corpus"], r["stratum"], r["kind"]) for r in rows))
