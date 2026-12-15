import sys; sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_critic")
from cload import *; from cload import _deep_equal
import collections
D = {"hermes": cached("fair_hermes_eval"), "xlam": cached("fair_xlam_eval")}
C = {c: [r for r in R if r["clean"]] for c, R in D.items()}; F = {c: [r for r in R if r["stratum"] == "F"] for c, R in D.items()}
def eff(r, pay):
    t = next(x for x in r["raw_tools"] if x["name"] == r["gt"]); o = dict(pay)
    for p in t["parameters"]:
        if not p.get("required", True) and p.get("default") is not None and p["name"] not in o: o[p["name"]] = p["default"]
    return {k: v for k, v in o.items() if v is not None}
def wval(r, s): return bool(s["hit"] and s["tool"] == r["gt"] and not s["ok"] and isinstance(s["pay"], dict) and set(eff(r, s["pay"])) == set(eff(r, r["ga"])))
def pick(r, b, l):
    s = r["sys"][b]; return r["sys"][l] if (not s["hit"] or s["gate"]) else s
for nm, S in (("all F", F), ("clean", C)):
    print("==", nm, "wrong-value rows (right tool, same keys after defaults, payload not equal) and P@hit")
    for c in S:
        line = {k: sum(wval(r, r["sys"][k]) for r in S[c]) for k in list(SC)+LL}; rs = {(b, l): (sum(wval(r, pick(r, b, l)) for r in S[c]), 100*sum(pick(r, b, l)["ok"] for r in S[c])/sum(pick(r, b, l)["hit"] for r in S[c])) for b in SC for l in LL}
        ph = {k: 100*sum(r["sys"][k]["ok"] for r in S[c])/sum(r["sys"][k]["hit"] for r in S[c]) for k in list(SC)+LL}
        print("  ", c, len(S[c]), "wVal", line, "| R+S ub", min(rs[("ub", l)][0] for l in LL), "-", max(rs[("ub", l)][0] for l in LL), "mb", min(rs[("mb", l)][0] for l in LL), "-", max(rs[("mb", l)][0] for l in LL))
        print("      P@hit", {k: round(v, 1) for k, v in ph.items()}, "| R+S ub %.1f-%.1f mb %.1f-%.1f" % (min(rs[("ub", l)][1] for l in LL), max(rs[("ub", l)][1] for l in LL), min(rs[("mb", l)][1] for l in LL), max(rs[("mb", l)][1] for l in LL)))
w = json.load(open(OUT + "/c8_wrong_values.json"))
for b in SC:
    t = collections.Counter(w[f"hermes|{b}"]["args"]) + collections.Counter(w[f"xlam|{b}"]["args"]); n = sum(t.values()); print("== wrong arguments on clean rows", b, "total", n, {k: (v, f"{100*v/n:.0f}%") for k, v in t.most_common()}, "rows", w[f"hermes|{b}"]["rows"] + w[f"xlam|{b}"]["rows"])
print("== rows scored right without a committed call", {(c, b): sum(r["sys"][b]["corr"] and not r["sys"][b]["hit"] for r in F[c]) for c in F for b in SC})
j = json.load(open(OUT + "/c5.json"))
for b in SC:
    t1 = sum(v[2] for k, v in j.items() if k.startswith(f"collapse|{b}|preds_fair")); t2 = sum(v[2] for k, v in j.items() if k.startswith(f"collapse|{b}|preds_full") and "adversarial" not in k); print("== duplicate-span refusals, F rows:", b, "Tier 1", t1, "Tier 2", t2)
print("== unseen-tool clean Hermes/scalars and paper bucket claim for mb+qwen_r, clean xLAM")
for lo, hi in ((1, 2), (3, 5), (6, 10)):
    S = [r for r in C["xlam"] if lo <= r["n_tools"] <= hi]; print("   ", lo, hi, len(S), "R+S mb+qwen_r %.1f qwen_r %.1f" % (100*np.mean([pick(r, "mb", "qwen_r")["ok"] for r in S]), 100*np.mean([r["sys"]["qwen_r"]["ok"] for r in S])))
