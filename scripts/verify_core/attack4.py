"""Does the reweighting result survive (a) lenient scoring, (b) leaving out the small heavy-weight cells? And which rows carry it?"""
import sys, json, collections
sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_core")
from core_lib import *
from core_lib import _deep_equal
src = open("/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_core/attack2.py").read()
exec(src[src.index("def nest"):src.index("def summary")])
C = {c: Corpus(c) for c in CORPORA}; RNG = np.random.default_rng(21); SY = list(BB) + LLMS
key = {c: np.array([str(r["metadata"].get("config")) + "|" + x for r, x in zip(D.raw, D.cx)]) for c, D in C.items()}
w = {}
for c, D in C.items():
    t, s = collections.Counter(key[c].tolist()), collections.Counter(key[c][D.clean].tolist()); w[c] = np.array([t[q] / s[q] if D.clean[i] else 0.0 for i, q in enumerate(key[c])])
    print(c, "cells: target F rows / clean rows / weight", {q: (t[q], s[q], round(t[q] / s[q], 2)) for q in t}, "effective n %.0f of %d" % (w[c].sum() ** 2 / (w[c] ** 2).sum(), D.clean.sum()))
def e(d):
    p, x = [], []
    for c, D in C.items():
        idx, rc, k, W = boot_weights(D.cluster, D.clean, 10000, RNG); s = np.bincount(rc, weights=(d[c] * w[c])[idx], minlength=k); n = np.bincount(rc, weights=w[c][idx], minlength=k); p.append(s.sum() / n.sum()); x.append((W @ s) / (W @ n))
    return p + [sum(p) / 2], ci((x[0] + x[1]) / 2)
for nm, eq in [("exact", payload_equal), ("dotted nested", eq_nest), ("dotted nested + extra optional args forgiven", eq_subset)]:
    com = {c: {m: D.score(m, eq=eq) & D.hit[m] for m in SY} for c, D in C.items()}
    for tag, sr in [("SpanCall", None), ("Router", False), ("Router+Schema", True)]:
        for b in BB:
            r = []
            for m in LLMS:
                r.append(e({c: (com[c][b] if sr is None else np.where(D.to_llm(b, sr), com[c][m], com[c][b])).astype(float) - com[c][m] for c, D in C.items()}))
            print("  reweighted, %-45s %-13s %s macro %+.1f..%+.1f below0 %d above0 %d of 6 | hermes %+.1f..%+.1f" % (nm, tag, b, 100 * min(x[0][2] for x in r), 100 * max(x[0][2] for x in r), sum(x[1][1] < 0 for x in r), sum(x[1][0] > 0 for x in r), 100 * min(x[0][0] for x in r), 100 * max(x[0][0] for x in r)))
D = C["hermes"]; g = D.clean & np.array([k.startswith("glaive") for k in key["hermes"]])
print("\nHermes clean glaive rows kept by ub under Router+Schema:", int((g & ~D.to_llm("ub", True)).sum()))
for m in LLMS:
    k = g & ~D.to_llm("ub", True); print("  ", SHORT[m], "ub right, LLM wrong", int((k & D.com["ub"] & ~D.com[m]).sum()), "| ub wrong, LLM right", int((k & ~D.com["ub"] & D.com[m]).sum()))
m = LLMS[0]; k = np.flatnonzero(g & ~D.to_llm("ub", True) & D.com["ub"] & ~D.com[m])
print("\nub right, gemma-nr wrong:")
for i in k: print("  ", D.sid[i], "| U>", D.raw[i]["utterance"][:230].replace("\n", " "), "\n       gold", json.dumps(D.gold[i]), "\n       llm ", D.pred[m][i]["tool_name"], json.dumps(D.pred[m][i]["payload"]), "now", D.raw[i]["current_time_iso"])
