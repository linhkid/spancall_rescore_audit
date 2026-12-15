import sys; sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_critic")
from cload import *; from cload import _deep_equal
import collections, re
res = {}
print("== G4: rule 'strings equal, or both ISO dates/times and one a prefix of the other'")
ISO = re.compile(r"^\d{4}-\d{2}-\d{2}")
def seq(a, b):
    if isinstance(a, dict) and isinstance(b, dict): return set(a) == set(b) and all(seq(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list): return len(a) == len(b) and all(map(seq, a, b))
    if isinstance(a, str) and isinstance(b, str): return a.strip() == b.strip() or (bool(ISO.match(a) and ISO.match(b)) and (a.startswith(b) or b.startswith(a)))
    return a == b
H = cached("fair_hermes_eval"); S = [r for r in H if r["clean"] or (r["stratum"] == "A" and r["kind"] != "r7" and not r["leaked"])]
com = [r for r in S if r["sys"]["ub"]["hit"] and r["sys"]["mb"]["hit"] and r["sys"]["ub"]["tool"] == r["sys"]["mb"]["tool"] and not r["sys"]["ub"]["gate"] and seq(r["sys"]["ub"]["pay"], r["sys"]["mb"]["pay"])]
d = {l: sum(r["sys"]["ub"]["ok"] - r["sys"][l]["ok"] for r in com) for l in LL}
print("   covered", len(com), f"{100*len(com)/len(S):.1f}%", "net rows", d, "upper end", round(100*max(d.values())/len(S), 2)); res["g4_iso_rule"] = (len(com), d)

print("== Tier 2 xLAM, clean all-scalar rows, by number of arguments whose gold value differs from the schema default")
def nfill(r):
    t = next((x for x in r["raw_tools"] if x["name"] == r["gt"]), None); pm = {p["name"]: p for p in t["parameters"]} if t else {}
    return sum(1 for a, v in r["ga"].items() if not (a in pm and pm[a].get("default") is not None and _deep_equal(pm[a]["default"], v)))
T = {sp: cached(sp, llms=False) for sp in ("full_xlam_eval", "full_xlam_test_ood_schema", "full_hermes_eval", "full_hermes_test_ood_schema")}
for sp, R in T.items():
    F = [r for r in R if r["stratum"] == "F"]; print("  ", sp, "rows", len(R), "F", len(F), "clean", sum(r["clean"] for r in F), "complex F", sum(r["cx"] == "complex" for r in F), "leaked", sum(r["leaked"] for r in F))
def fixd(r, b):
    """committed-only exact after committing calls refused only for a zero joint margin"""
    s = r["sys"][b]
    if s["ok"]: return 1.0
    return float(bool(not s["hit"] and str(s["reason"] or "").startswith("low_joint_margin") and s["margin"] == 0 and s["corr"]))
def clus2(A, B, f, key, n=10000, seed=0):
    rng = np.random.default_rng(seed); o = []
    for Y in (A, B):
        d = np.array([f(r) for r in Y], float); u, inv = np.unique([key(r) for r in Y], return_inverse=True); s = np.bincount(inv, weights=d); c = np.bincount(inv).astype(float); ix = rng.integers(0, len(u), size=(n, len(u))); o.append((s[ix].sum(1)/c[ix].sum(1), d.mean()))
    dd = 100*(o[1][0]-o[0][0]); return 100*(o[1][1]-o[0][1]), np.percentile(dd, 2.5), np.percentile(dd, 97.5), 100*o[0][1], 100*o[1][1]
ID, UN = [[r for r in T[s] if r["clean"] and r["cx"] == "normal"] for s in ("full_xlam_eval", "full_xlam_test_ood_schema")]
for r in ID + UN: r["nf"] = nfill(r)
for nm, flt in (("all", lambda r: True), ("<=1 to fill", lambda r: r["nf"] <= 1), (">=2 to fill", lambda r: r["nf"] >= 2)):
    a, b = [r for r in ID if flt(r)], [r for r in UN if flt(r)]
    for bb in SC:
        for fn, f in (("stored", lambda r: float(r["sys"][bb]["ok"])), ("zero-margin fix", lambda r: fixd(r, bb))):
            vs, vt = clus2(a, b, f, lambda r: r["src"]), clus2(a, b, f, lambda r: r["gt"]); res[f"t2|{nm}|{bb}|{fn}"] = (len(a), len(b), vs, vt)
            print(f"   {nm:12s}{bb} {fn:16s} n {len(a)}/{len(b)} ID {vs[3]:.1f} unseen {vs[4]:.1f} diff {vs[0]:+.1f} by example [{vs[1]:+.1f}, {vs[2]:+.1f}] by tool [{vt[1]:+.1f}, {vt[2]:+.1f}]")
print("   refused at exactly zero margin, clean scalar: ID", {b: sum(not r["sys"][b]["hit"] and str(r["sys"][b]["reason"]).startswith("low_joint_margin") and r["sys"][b]["margin"] == 0 for r in ID) for b in SC}, "unseen F", {b: sum(not r["sys"][b]["hit"] and str(r["sys"][b]["reason"]).startswith("low_joint_margin") and r["sys"][b]["margin"] == 0 for r in T["full_xlam_test_ood_schema"] if r["stratum"] == "F") for b in SC})
print("== Hermes unseen: gold tool also in ID file")
idt = {r["gt"] for r in T["full_hermes_eval"]}; HU = [r for r in T["full_hermes_test_ood_schema"] if r["stratum"] == "F"]
print("   F rows with tool in ID:", sum(r["gt"] in idt for r in HU), "/", len(HU)); HC = [r for r in HU if r["clean"]]
for nm, Y in (("in ID", [r for r in HC if r["gt"] in idt]), ("not in ID", [r for r in HC if r["gt"] not in idt])): print("   clean", nm, len(Y), {b: (sum(r["sys"][b]["ok"] for r in Y), round(100*np.mean([r["sys"][b]["ok"] for r in Y]), 1)) for b in SC}, "complex", sum(r["cx"] == "complex" for r in Y))

print("== share of natural (unaugmented) rows that are stratum A, i.e. some gold value is not copyable")
for sp in ("full_hermes_eval", "full_xlam_eval", "full_hermes_test_ood_schema", "full_xlam_test_ood_schema"):
    N = [r for r in T[sp] if r["kind"] == "natural"]; NC = [r for r in N if not r["has_ctx"]]
    print(f"   {sp}: natural rows {len(N)}, stratum A {sum(r['stratum']=='A' for r in N)} ({100*np.mean([r['stratum']=='A' for r in N]):.1f}%); without conversation context {len(NC)}, A {100*np.mean([r['stratum']=='A' for r in NC]):.1f}%"); res[f"natA|{sp}"] = (len(N), sum(r["stratum"] == "A" for r in N))
print("== A_clean accuracy Tier 1")
for c, sp in (("hermes", "fair_hermes_eval"), ("xlam", "fair_xlam_eval")):
    A = [r for r in cached(sp) if r["cohort"] == "A_clean"]; print("  ", c, len(A), {k: (sum(r["sys"][k]["ok"] for r in A), round(100*np.mean([r["sys"][k]["ok"] for r in A]), 1), round(100*np.mean([r["sys"][k]["hit"] and not r["sys"][k]["ok"] for r in A]), 1)) for k in list(SC)+LL})
json.dump(res, open(OUT + "/c9_tier2.json", "w"), indent=0, default=float)
