import sys
sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_core")
from core_lib import *
for c in CORPORA:
    D = Corpus(c)
    for b in BB:
        last = {p["sample_id"]: p for p in D.pred[b + "_all"]}
        P = [last[s] for s in D.sid]
        off = np.array([match(g, t, s, p) for g, t, s, p in zip(D.gold, D.gold_tool, D.schema, P)]); com = off & np.array([bool(p["hit"]) for p in P])
        print(c, b, "official same-row %d/%d=%.4f  by-id(last copy) %d/%d=%.4f | committed %.4f vs %.4f | committed clean %.4f vs %.4f" % (
            D.off[b].sum(), D.n, D.off[b].mean(), off.sum(), D.n, off.mean(), D.com[b].mean(), com.mean(), D.com[b][D.clean].mean(), com[D.clean].mean()))
