"""Small print-out of the figures quoted in the report that earlier scripts only showed as ranges."""
import sys, json, collections
sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_core")
from core_lib import *
V = json.load(open(OUT + "core_values.json")); C = {c: Corpus(c) for c in CORPORA}
print("C3 per-corpus intervals, widest towards zero:")
for b in BB:
    for c in CORPORA:
        m = max(LLMS, key=lambda m: V["pairwise"][b + "-" + m]["clean"][c]["ci"][1]); e = V["pairwise"][b + "-" + m]["clean"][c]; print("  ", b, c, SHORT[m], "%.1f [%.1f, %.1f]" % (100 * e["est"], 100 * e["ci"][0], 100 * e["ci"][1]))
print("C4 per corpus:", {(b, c): tuple(round(100 * f([V["routers"][b + "+" + m + "|router"]["clean"]["diff"][c]["est"] for m in LLMS]), 1) for f in (min, max)) for b in BB for c in CORPORA})
print("C7 per corpus, router+schema all F:", {(b, c): tuple(round(100 * f([V["routers"][b + "+" + m + "|router_schema"]["F"]["diff"][c]["est"] for m in LLMS]), 1) for f in (min, max)) for b in BB for c in CORPORA})
print("C7 intervals above 0 (macro):", sum(V["routers"][b + "+" + m + "|router_schema"]["F"]["diff"]["macro"]["ci"][0] > 0 for b in BB for m in LLMS), "of 12")
for s, nm in [("F", "all F"), ("clean", "clean")]:
    for q in ["router", "router_schema"]:
        for c in CORPORA:
            sv = [100 * V["routers"][b + "+" + m + "|" + q][s]["tokens"][c]["saving"] for b in BB for m in LLMS]; sh = {b: round(100 * V["routers"][b + "+" + LLMS[0] + "|" + q][s]["llm_share"][c]["est"], 1) for b in BB}
            print("  ", nm, q, c, "LLM share", sh, "token saving %.1f..%.1f" % (min(sv), max(sv)))
for q in ["router", "router_schema"]:
    a = [V["routers"][b + "+" + m + "|" + q]["all_rows_FA"] for b in BB for m in LLMS]
    print("   all 1,735 rows (F + A)", q, "hermes share %s saving %.1f..%.1f | xlam share %s saving %.1f..%.1f" % (sorted({round(100 * x["hermes"]["llm_share"], 1) for x in a}), 100 * min(x["hermes"]["saving"] for x in a), 100 * max(x["hermes"]["saving"] for x in a), sorted({round(100 * x["xlam"]["llm_share"], 1) for x in a}), 100 * min(x["xlam"]["saving"] for x in a), 100 * max(x["xlam"]["saving"] for x in a)))
# decomposition of the uncorrected Router+Schema macro gain into swap / leaked / clean rows
print("Where the uncorrected gain comes from (sum of per-row differences / 1277, pp):")
for b in BB:
    for c, D in C.items():
        parts = {}
        for nm, mk in {"swap": D.swap, "leaked non-swap": D.leak & ~D.swap, "clean": D.clean}.items():
            v = [100 * (np.where(D.to_llm(b, True), D.com[m], D.com[b]).astype(float) - D.com[m])[mk].sum() / D.n for m in LLMS]; parts[nm] = "%+.1f..%+.1f" % (min(v), max(v))
        print("  ", b, c, parts)
g = np.load(OUT + "hermes_leak_group.npy"); D = C["hermes"]; lk = D.leak & ~D.swap
print("leaked non-swap Hermes rows whose final turn does not ask for the gold:", int((lk & (g != "answer to the final turn = gold")).sum()), "of", int(lk.sum()))
print("duplicates: F extra rows", {c: D.n - len(set(D.sid)) for c, D in C.items()})
