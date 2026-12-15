import json, sys
from collections import Counter
P = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/out/tier1_rows.jsonl"
rows = [json.loads(l) for l in open(P, encoding="utf-8")]
print("rows", len(rows))
r = rows[0]
print("top-level keys:", list(r.keys()))
print("sys keys:", list(r["sys"].keys()))
for k, v in r["sys"].items():
    print(k, list(v.keys()))
try:
    import pandas
    print("pandas", pandas.__version__)
except Exception as e:
    print("no pandas", e)
import numpy
print("numpy", numpy.__version__)
print(Counter((r["corpus"], r["stratum"]) for r in rows))
print(Counter((r["corpus"], r["stratum"], r["kind"]) for r in rows))
