"""xLAM unseen-schema against in-distribution accuracy at the same number of gold arguments (the unseen file has no array/object calls
and mostly one-argument calls, so the overall averages are not comparable). Clean all-scalar rows, committed-only exact match.
Output: out/final/tier2_by_args.csv
"""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); from rescore_paths import AUDIT as A
OUT = A / "out/final"
rows = [json.loads(l) for l in open(A / "out/tier2/tier2_rows.jsonl", encoding="utf-8")]
ok = lambda r: r["stratum"] == "F" and r["kind"] != "swap" and not r["ctx_has_gold_call"] and r["complexity"] == "normal"
I = [r for r in rows if r["split"] == "full_xlam_eval" and ok(r)]; U = [r for r in rows if r["split"] == "full_xlam_test_ood_schema" and ok(r)]
rng = np.random.default_rng(20261215); B = 10000
def boot(S, s):
    ix = {}; cl = np.array([ix.setdefault(r["root"], len(ix)) for r in S]); G = len(ix)
    v = np.bincount(cl, weights=np.array([float(r["sys"][s]["ok"]) for r in S]), minlength=G); m = np.bincount(cl, minlength=G).astype(float)
    W = rng.multinomial(G, np.full(G, 1 / G), size=B).astype(float); return (W @ v) / (W @ m)
na = lambda r: len(r["gold_args"]); out = []
for lab, f in (("0 or 1", lambda n: n <= 1), ("2", lambda n: n == 2), ("3 or more", lambda n: n >= 3), ("all", lambda n: True)):
    a = [r for r in I if f(na(r))]; b = [r for r in U if f(na(r))]
    for s in ("ub", "mb"):
        pa = np.mean([r["sys"][s]["ok"] for r in a]); pb = np.mean([r["sys"][s]["ok"] for r in b]); d = boot(b, s) - boot(a, s)
        out.append({"gold_arguments": lab, "backbone": s, "n_id": len(a), "share_of_id_pct": round(100*len(a)/len(I), 1), "n_unseen": len(b), "share_of_unseen_pct": round(100*len(b)/len(U), 1),
                    "id_pct": round(100*pa, 1), "unseen_pct": round(100*pb, 1), "diff_pp": round(100*(pb-pa), 1), "lo": round(100*np.percentile(d, 2.5), 1), "hi": round(100*np.percentile(d, 97.5), 1)})
w8 = {lab: np.mean([1.0 if f(na(r)) else 0.0 for r in I]) for lab, f in (("0 or 1", lambda n: n <= 1), ("2", lambda n: n == 2), ("3 or more", lambda n: n >= 3))}
for s in ("ub", "mb"):
    adj = sum(w8[x["gold_arguments"]] * x["unseen_pct"] for x in out if x["backbone"] == s and x["gold_arguments"] in w8); base = next(x["id_pct"] for x in out if x["backbone"] == s and x["gold_arguments"] == "all")
    print(f"{s}: unseen accuracy reweighted to the in-distribution mix of argument counts = {adj:.1f} vs in-distribution {base:.1f}")
with open(OUT / "tier2_by_args.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
for x in out: print(x)
