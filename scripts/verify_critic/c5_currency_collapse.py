import sys; sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_critic")
from cload import *; from cload import _deep_equal
import glob, collections
res = {}
print("== pointer_collapse refusals per stored file (committed calls cannot contain one because the guard refuses them)")
for b, d in SC.items():
    for p in sorted(glob.glob(f"{REPO}/results/v4_eval/{d}/preds_*.jsonl")):
        R = jl(p); pc = [r for r in R if str(r.get("abstain_reason") or "").startswith("pointer_collapse")]
        res[f"collapse|{b}|{os.path.basename(p)}"] = (len(pc), len(R), sum(r["stratum"] == "F" for r in pc)); print(f"  {b} {os.path.basename(p):52s} {len(pc):4d} of {len(R)} rows, F {sum(r['stratum']=='F' for r in pc)}")
D = {"hermes": cached("fair_hermes_eval"), "xlam": cached("fair_xlam_eval")}
A = [r for r in D["hermes"] if r["stratum"] == "A" and r["gt"] == "convert_currency"]
print("== gold parameter names of the stratum-A currency rows:", collections.Counter(tuple(sorted(r["ga"])) for r in A).most_common(5), "tools' parameter names:", collections.Counter(tuple(p["name"] for t in r["raw_tools"] if t["name"] == r["gt"] for p in t["parameters"]) for r in A).most_common(3))
def side(v):
    v = str(v).lower(); u, e = ("usd" in v or "dollar" in v), ("eur" in v)
    return "usd" if u and not e else ("eur" if e and not u else ("both" if u and e else v))
def pair(g):
    f = next((k for k in g if "from" in k.lower() or "source" in k.lower() or "base" in k.lower()), None); t = next((k for k in g if k.lower().startswith("to") or "target" in k.lower() or "to_" in k.lower()), None); return f, t
def tab(S, nm):
    for k in list(SC) + LL:
        ct = collections.Counter()
        for r in S:
            f, t = pair(r["ga"]); s = r["sys"][k]
            if not f or not t: ct["gold has no from/to pair"] += 1; continue
            if not s["hit"]: ct["no call"] += 1; continue
            p = s["pay"] or {}; pr = (side(p.get(f)), side(p.get(t))); g = (side(r["ga"][f]), side(r["ga"][t]))
            ct["reversed" if pr == g[::-1] else "right direction" if pr == g else "other"] += 1
        res[f"currency|{nm}|{k}"] = dict(ct); print("  ", nm, len(S), k, dict(ct))
S1 = [r for r in A if r["kind"] != "r7" and not r["leaked"]]
tab(S1, "A, not r7, not leaked"); tab([r for r in A if r["kind"] == "r7"], "A, r7")
tab([r for r in D["hermes"] if r["stratum"] == "F" and r["gt"] == "convert_currency" and r["leaked"]], "F, leaked"); tab([r for r in D["hermes"] if r["clean"] and r["gt"] == "convert_currency"], "F, clean")
print("   distinct request texts (case-folded) among the 40:", len({r["utt"].strip().lower() for r in S1}), "distinct source examples", len({r["src"] for r in S1}))
for r in S1[:4]: print("     ", r["utt"][:110].replace("\n", " "), "| gold", r["ga"], "| ub", r["sys"]["ub"]["pay"], "| mb", r["sys"]["mb"]["pay"], "| conf ub", round(r["sys"]["ub"]["conf"], 4))
print("== flight reversal")
for r in D["hermes"]:
    if "kayaking trip" in r["utt"]:
        print("  ", r["sid"], r["stratum"], r["cohort"], "| gold", {x: r["ga"].get(x) for x in ("departure_city", "destination_city")})
        for k in list(SC) + LL: print("      ", k, {x: (r["sys"][k]["pay"] or {}).get(x) for x in ("departure_city", "destination_city")}, "conf", r["sys"][k].get("conf"))
print("== reversals by SpanCall on F rows that are not swap rows (xLAM)")
def rev(p, g):
    ks = [k for k in g if isinstance(p, dict) and k in p]
    return next(((a, b) for i, a in enumerate(ks) for b in ks[i+1:] if not _deep_equal(g[a], g[b]) and _deep_equal(p[a], g[b]) and _deep_equal(p[b], g[a])), None)
for r in D["xlam"]:
    for b in SC:
        s = r["sys"][b]
        if r["clean"] and s["hit"] and s["tool"] == r["gt"] and rev(s["pay"], r["ga"]): print("   ", b, rev(s["pay"], r["ga"]), "|", r["utt"][:110], "| gold", json.dumps(r["ga"])[:110], "| pred", json.dumps(s["pay"])[:110])
json.dump(res, open(OUT + "/c5.json", "w"), indent=0, default=float)
