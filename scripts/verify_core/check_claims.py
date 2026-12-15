"""Compare every number in claims/core.md with my saved values; intervals under 5 seeds and a second method."""
import sys, json
sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_core")
from core_lib import *
V = json.load(open(OUT + "core_values.json")); S, RT, PW = V["systems"], V["routers"], V["pairwise"]
G = lambda m, k, c: 100 * S[m][k][c]["est"]
rows = []
def chk(tag, claimed, mine, nd=1):
    claimed = list(claimed); ok = all(abs(round(a + 0.0, nd) - round(b, nd)) < 1e-9 for a, b in zip(claimed, mine))
    near = all(abs(a - b) <= 0.5 * 10 ** -nd + 1e-9 for a, b in zip(claimed, mine))
    rows.append((tag, claimed, [round(x, 3) for x in mine], "match" if ok or near else "MISMATCH")); print("%-58s claimed %-26s mine %-34s %s" % (tag, claimed, [round(x, 3) for x in mine], rows[-1][3]))
rng_ = lambda vals: (min(vals), max(vals))
CO = ["hermes", "xlam"]
for b, o, k, mac in [("ub", (68.7, 76.6), (65.2, 72.2), 68.7), ("mb", (60.1, 79.1), (56.3, 75.2), 65.7)]:
    chk("C1 official " + b, o, [G(b, "official_F", c) for c in CO]); chk("C1 committed " + b, k + (mac,), [G(b, "committed_F", c) for c in CO + ["macro"]])
for c, cl in [("hermes", (38.1, 42.7)), ("xlam", (74.5, 79.7)), ("macro", (58.4, 60.7))]: chk("C1 LLM range " + c, cl, rng_([G(m, "committed_F", c) for m in LLMS]))
print("C1 LLM official == committed on every corpus:", all(S[m]["n_correct"][c]["official_F"] == S[m]["n_correct"][c]["committed_F"] for m in LLMS for c in CO))
chk("C2 n", (258, 1056), [V["counts"][c]["clean"] for c in CO], 0)
for b, cl in [("ub", (53.5, 71.9)), ("mb", (45.7, 75.1))]: chk("C2 clean " + b, cl, [G(b, "committed_clean", c) for c in CO])
for c, cl in [("hermes", (85.3, 88.8)), ("xlam", (86.4, 92.2))]: chk("C2 LLM range " + c, cl, rng_([G(m, "committed_clean", c) for m in LLMS]))
for b, cl in [("ub", (-27.8, -24.1)), ("mb", (-30.0, -26.4))]: chk("C3 macro " + b, cl, rng_([100 * PW[b + "-" + m]["clean"]["macro"]["est"] for m in LLMS]))
R = lambda b, nm, s, q, c: [100 * RT[b + "+" + m + "|" + nm][s][q][c]["est"] for m in LLMS]
for b, cl in [("ub", (-16.3, -13.3)), ("mb", (-18.4, -15.3))]: chk("C4 router macro " + b, cl, rng_(R(b, "router", "clean", "diff", "macro")))
for b, c, cl in [("ub", "hermes", (-12.0, -9.7)), ("mb", "hermes", (-15.9, -13.2)), ("ub", "xlam", (-1.0, 3.0)), ("mb", "xlam", (1.2, 5.4)), ("ub", "macro", (-6.5, -4.2)), ("mb", "macro", (-7.3, -4.7))]:
    chk("C5 router+schema %s %s" % (b, c), cl, rng_(R(b, "router_schema", "clean", "diff", c)))
sh = lambda c: rng_([x for b in BB for x in R(b, "router_schema", "clean", "llm_share", c)])
chk("C6 LLM share hermes", (42, 44), sh("hermes"), 0); chk("C6 LLM share xlam", (26, 26), sh("xlam"), 0)
tk = lambda c, s="clean": rng_([100 * RT[b + "+" + m + "|router_schema"][s]["tokens"][c]["saving"] for b in BB for m in LLMS])
chk("C6 token saving hermes", (55, 59), tk("hermes"), 0); chk("C6 token saving xlam", (70, 75), tk("xlam"), 0)
for b, cl in [("ub", (20.9, 22.7)), ("mb", (19.6, 21.3))]: chk("C7 F rows macro " + b, cl, rng_(R(b, "router_schema", "F", "diff", "macro")))
for c, cxn, n, u, mb_, ll in [("hermes", "normal", 175, 64.0, 56.0, (92.0, 95.4)), ("hermes", "complex", 83, 31.3, 24.1, (66.3, 77.1)), ("xlam", "normal", 892, 80.7, 83.6, (86.7, 93.0)), ("xlam", "complex", 164, 23.8, 28.7, (84.8, 87.8))]:
    k = "committed_clean_" + cxn
    chk("C8 n %s %s" % (c, cxn), (n,), [V["counts"][c]["cx_clean"][cxn]], 0); chk("C8 ub mb %s %s" % (c, cxn), (u, mb_), [G("ub", k, c), G("mb", k, c)]); chk("C8 LLM range %s %s" % (c, cxn), ll, rng_([G(m, k, c) for m in LLMS]))
print("\nMISMATCHES:", [r for r in rows if r[3] != "match"])

# intervals: 5 seeds, percentile and basic
C = {c: Corpus(c) for c in CORPORA}
print("\nC3 / C5 intervals over 5 seeds")
tot = {}
for seed in range(5):
    rng = np.random.default_rng(1000 + seed)
    W = {c: boot_weights(C[c].cluster, C[c].clean, 10000, rng) for c in CORPORA}
    for b in BB:
        for m in LLMS:
            bs, pt = {}, {}
            for c, D in C.items():
                d1 = D.com[b].astype(float) - D.com[m]; d2 = np.where(D.to_llm(b, True), D.com[m], D.com[b]).astype(float) - D.com[m]; d3 = np.where(D.to_llm(b, False), D.com[m], D.com[b]).astype(float) - D.com[m]
                for q, d in [("C3", d1), ("C5", d2), ("C4", d3)]:
                    x = boot_mean(d, *W[c]); p = d[D.clean].mean(); lo, hi = ci(x); bs[q, c], pt[q, c] = x, p
                    tot.setdefault((q, c, b, SHORT[m]), []).append((p, lo, hi, 2 * p - hi, 2 * p - lo))
            for q in ["C3", "C4", "C5"]:
                x = (bs[q, "hermes"] + bs[q, "xlam"]) / 2; p = (pt[q, "hermes"] + pt[q, "xlam"]) / 2; lo, hi = ci(x); tot.setdefault((q, "macro", b, SHORT[m]), []).append((p, lo, hi, 2 * p - hi, 2 * p - lo))
for q in ["C3", "C4", "C5"]:
    for b in BB:
        for c in ["hermes", "xlam", "macro"]:
            ks = [k for k in tot if k[0] == q and k[2] == b and k[1] == c]
            below = [sum(t[k][s][2] < 0 for k in ks) for t in [tot] for s in range(5)]; above = [sum(tot[k][s][1] > 0 for k in ks) for s in range(5)]
            bb = [sum(tot[k][s][4] < 0 for k in ks) for s in range(5)]; ba = [sum(tot[k][s][3] > 0 for k in ks) for s in range(5)]
            print(q, b, "%-6s" % c, "of 6 LLMs: below 0 per seed", below, "above 0", above, "| basic bootstrap below", bb, "above", ba)
print("\nC5 xLAM mb intervals (seed 0):", {k[3]: "%+.2f [%+.2f, %+.2f]" % tuple(100 * x for x in tot[k][0][:3]) for k in tot if k[0] == "C5" and k[1] == "xlam" and k[2] == "mb"})
print("C5 xLAM ub intervals (seed 0):", {k[3]: "%+.2f [%+.2f, %+.2f]" % tuple(100 * x for x in tot[k][0][:3]) for k in tot if k[0] == "C5" and k[1] == "xlam" and k[2] == "ub"})
