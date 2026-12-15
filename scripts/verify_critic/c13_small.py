import sys; sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_critic")
from cload import *; from cload import _deep_equal
D = {"hermes": cached("fair_hermes_eval"), "xlam": cached("fair_xlam_eval")}
C = {c: [r for r in R if r["clean"]] for c, R in D.items()}
def ok(r, k): return float(r["sys"][k]["ok"])
print("== mb - each LLM, clean xLAM");
for l in LL: print("  ", l, "%+.1f [%+.1f, %+.1f]" % boot([ok(r, "mb") - ok(r, l) for r in C["xlam"]], [r["src"] for r in C["xlam"]]))
print("== ub - each LLM, clean Hermes")
for l in LL: print("  ", l, "%+.1f [%+.1f, %+.1f]" % boot([ok(r, "ub") - ok(r, l) for r in C["hermes"]], [r["src"] for r in C["hermes"]]))
print("== rows kept by Router+Schema (committed, predicted tool all-scalar), clean")
for c in C:
    for b in SC:
        S = [r for r in C[c] if r["sys"][b]["hit"] and not r["sys"][b]["gate"]]; v = {k: 100*np.mean([ok(r, k) for r in S]) for k in [b]+LL}
        print("  ", c, b, len(S), f"{sum(ok(r,b) for r in S):.0f} right = {v[b]:.1f}; LLMs {min(v[l] for l in LL):.1f}-{max(v[l] for l in LL):.1f}")
print("== wrong values per system, clean rows, paper's wVal notion: right tool, keys equal after defaults, payload not equal")
print("== Router+Schema over all 1,735 rows: LLM share and token saving, macro as in the paper")
for b in SC:
    o = []
    for l in LL:
        s = []; sh = []
        for c in D:
            t = np.array([r["sys"][l]["tin"] + r["sys"][l]["tout"] for r in D[c]], float); u = np.array([(not r["sys"][b]["hit"]) or r["sys"][b]["gate"] for r in D[c]]); s.append((t[u].sum()/len(t), t.mean())); sh.append(u.mean())
        o.append((100*(1 - (s[0][0]+s[1][0])/(s[0][1]+s[1][1])), 100*np.mean(sh)))
    print("  ", b, "saving", f"{min(x[0] for x in o):.1f}-{max(x[0] for x in o):.1f}", "LLM share", f"{min(x[1] for x in o):.1f}-{max(x[1] for x in o):.1f}")
print("== swap rows: does the stored gold contradict? match rates"); 
for c in D:
    S = [r for r in D[c] if r["stratum"] == "F" and r["kind"] == "swap"]; print("  ", c, len(S), {k: (round(100*np.mean([r["sys"][k]["ok"] for r in S]), 1), round(100*np.mean([bool(r["sys"][k].get("ok_s")) for r in S]), 1)) for k in list(SC)+LL})
print("== clean F + clean A accuracy (all requests with a gold call, no repeat of the gold in context, no swap, no injected character)")
for c in D:
    S = [r for r in D[c] if r["clean"] or (r["stratum"] == "A" and r["kind"] != "r7" and not r["leaked"])]; print("  ", c, len(S), {k: round(100*np.mean([ok(r, k) for r in S]), 1) for k in list(SC)+LL})
