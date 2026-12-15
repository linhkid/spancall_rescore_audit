import sys; sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_critic")
from cload import *
import collections
for sp in ("fair_hermes_eval", "fair_xlam_eval"):
    R = cached(sp); F = [r for r in R if r["stratum"] == "F"]; C = [r for r in F if r["clean"]]
    print(sp, len(R), "F", len(F), "clean", len(C), "swap", sum(r["kind"] == "swap" for r in F), "leaked", sum(r["leaked"] for r in F), "ctx", sum(r["has_ctx"] for r in F), dict(collections.Counter(r["cohort"] for r in R)))
    for k in list(SC) + LL:
        f = lambda X, a: 100 * np.mean([x["sys"][k][a] for x in X])
        print(f"  {k:11s} official F {f(F,'corr'):.2f} committed F {f(F,'ok'):.2f} | clean {f(C,'ok'):.2f}  commit% clean {f(C,'hit'):.2f}")
