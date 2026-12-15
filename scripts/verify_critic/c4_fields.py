import sys; sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_critic")
from cload import *; from cload import _deep_equal
import glob, collections
print("== keys present in SpanCall prediction rows; does any row carry the span fields the collapse counter reads?")
for d in SC.values():
    for p in sorted(glob.glob(f"{REPO}/results/v4_eval/{d}/preds_*.jsonl")):
        n = w = 0; ks = collections.Counter()
        for r in jl(p):
            n += 1; ks.update(r.keys()); w += bool(r.get("parameters")) or bool((r.get("features") or {}).get("pointer_collapsed"))
            for c in r.get("calls") or []: ks.update("calls." + x for x in c)
        print("  ", os.path.basename(p), d[:14], "rows", n, "rows with parameters/pointer_collapsed", w)
print("   keys:", sorted(ks))
D = {"hermes": cached("fair_hermes_eval"), "xlam": cached("fair_xlam_eval")}
print("== abstain reasons on F and A rows")
for c in D:
    for b in SC:
        for st in "FA": print("  ", c, b, st, collections.Counter(r["sys"][b]["reason"] for r in D[c] if r["stratum"] == st and not r["sys"][b]["hit"]).most_common(8))
print("== same value for two parameters, gold differs: the SpanCall rows, and LLM counts on clean rows only")
def dup(r, k):
    s = r["sys"][k]
    if not (s["hit"] and s["tool"] == r["gt"] and isinstance(s["pay"], dict)): return None
    ks = [a for a in r["ga"] if a in s["pay"] and isinstance(s["pay"][a], (str, int, float)) and not isinstance(s["pay"][a], bool)]
    for i, a in enumerate(ks):
        for b in ks[i+1:]:
            if type(s["pay"][a]) == type(s["pay"][b]) and s["pay"][a] == s["pay"][b] and not _deep_equal(r["ga"][a], r["ga"][b]): return a, b
for c in D:
    print("  ", c, "clean rows:", {k: sum(bool(dup(r, k)) for r in D[c] if r["clean"]) for k in list(SC)+LL})
    for r in D[c]:
        for b in SC:
            if dup(r, b): print("    ", c, b, r["stratum"], r["kind"], dup(r, b), "|", r["utt"][:90].replace("\n", " "), "| gold", json.dumps(r["ga"])[:130], "| pred", json.dumps(r["sys"][b]["pay"])[:130])
print("== currency rows in stratum A")
A = [r for r in D["hermes"] if r["stratum"] == "A" and r["gt"] == "convert_currency"]
def side(v):
    v = str(v).lower()
    return "usd" if ("usd" in v or "dollar" in v) and "eur" not in v else ("eur" if "eur" in v and "dollar" not in v and "usd" not in v else v)
def fk(g): 
    f = next((k for k in g if "from" in k), None); t = next((k for k in g if "to_" in k or k == "to" or "target" in k), None); return f, t
for b in list(SC)+LL:
    ct = collections.Counter()
    for r in A:
        f, t = fk(r["ga"]); s = r["sys"][b]
        if not s["hit"]: ct["no call"] += 1; continue
        pf, pt = side(s["pay"].get(f)), side(s["pay"].get(t)); gf, gt_ = side(r["ga"][f]), side(r["ga"][t])
        ct["reversed" if (pf, pt) == (gt_, gf) else ("right direction" if (pf, pt) == (gf, gt_) else "other")] += 1
    print("  ", b, len(A), dict(ct), "clean A (not r7, not leaked):", )
A2 = [r for r in A if r["kind"] != "r7" and not r["leaked"]]
for b in list(SC)+LL:
    ct = collections.Counter()
    for r in A2:
        f, t = fk(r["ga"]); s = r["sys"][b]
        if not s["hit"]: ct["no call"] += 1; continue
        pf, pt = side(s["pay"].get(f)), side(s["pay"].get(t)); gf, gt_ = side(r["ga"][f]), side(r["ga"][t])
        ct["reversed" if (pf, pt) == (gt_, gf) else ("right direction" if (pf, pt) == (gf, gt_) else "other")] += 1
    print("   not r7, not leaked:", b, len(A2), dict(ct))
for r in A2[:3]: print("    ", r["utt"][:120], "| gold", r["ga"], "| ub", r["sys"]["ub"]["pay"], "| mb", r["sys"]["mb"]["pay"])
print("== clean F currency rows"); 
for r in [r for r in D["hermes"] if r["clean"] and "currency" in r["gt"]]: print("    ", r["utt"][:100], "|", r["ga"], "|", r["sys"]["ub"]["pay"], "|", r["sys"]["mb"]["pay"])
print("== flight reversal row: every system")
for r in D["hermes"]:
    if r["stratum"] == "A" and "kayaking trip" in r["utt"]:
        print(r["sid"], r["cohort"], r["utt"][:260]); 
        for k in list(SC)+LL: print("    ", k, {x: r["sys"][k]["pay"].get(x) for x in ("departure_city", "destination_city")} if r["sys"][k]["pay"] else None)
