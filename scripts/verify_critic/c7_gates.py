import sys; sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_critic")
from cload import *; from cload import _deep_equal
import collections
D = {"hermes": cached("fair_hermes_eval"), "xlam": cached("fair_xlam_eval")}
res = {}
def canon(p): return json.dumps(p, sort_keys=True, ensure_ascii=False)
EQ = {"json string": lambda r, a, b: canon(a) == canon(b), "python ==": lambda r, a, b: a == b,
      "_deep_equal": lambda r, a, b: _deep_equal(a, b)}
from spancall.eval.llm_parity import load_samples
SCH = {}
for c, sp in (("hermes", "fair_hermes_eval"), ("xlam", "fair_xlam_eval")):
    s, _ = load_samples(f"{AUD}/eval_v4/{sp}.jsonl"); SCH[c] = s
def tol(c): return lambda r, a, b: payload_equal(a, b, find_tool_schema(SCH[c][r["i"]], r["sys"]["ub"]["tool"]))
print("== agreement gate (+ schema gate) under four equality rules")
for c in D:
    CF = [r for r in D[c] if r["clean"]]; CA = [r for r in D[c] if r["stratum"] == "A" and r["kind"] != "r7" and not r["leaked"]]
    for nm, S in (("clean F", CF), ("clean F+A", CF + CA)):
        src = [r["src"] for r in S]
        for en, ef in {**EQ, "payload_equal": tol(c)}.items():
            com = [bool(r["sys"]["ub"]["hit"] and r["sys"]["mb"]["hit"] and r["sys"]["ub"]["tool"] == r["sys"]["mb"]["tool"] and not r["sys"]["ub"]["gate"] and ef(r, r["sys"]["ub"]["pay"], r["sys"]["mb"]["pay"])) for r in S]
            out = []; sv = []
            for l in LL:
                d = [(r["sys"]["ub"]["ok"] - r["sys"][l]["ok"]) if k else 0 for r, k in zip(S, com)]; out.append((l,) + boot(d, src)); 
                t = np.array([r["sys"][l]["tin"] + r["sys"][l]["tout"] for r in S], float); sv.append(100 * t[np.array(com)].sum() / t.sum())
            pr = np.mean([r["sys"]["ub"]["ok"] for r, k in zip(S, com) if k])
            res[f"agree|{c}|{nm}|{en}"] = dict(n=len(S), cover=sum(com), prec=float(pr), diffs=out, save=sv)
            print(f"  {c:7s}{nm:10s}{en:14s} n={len(S)} covered {sum(com)} ({100*np.mean(com):.1f}%) prec {100*pr:.1f} diff {min(o[1] for o in out):+.2f}..{max(o[1] for o in out):+.2f} ({max(out, key=lambda o:o[1])[0]}, rows {round(max(o[1] for o in out)*len(S)/100)}) below0 {sum(o[3]<0 for o in out)} above0 {sum(o[2]>0 for o in out)} save {min(sv):.2f}-{max(sv):.2f}")
print("== which rows differ between the json-string and the tolerant rule, Hermes clean F+A")
S = [r for r in D["hermes"] if r["clean"] or (r["stratum"] == "A" and r["kind"] != "r7" and not r["leaked"])]
for r in S:
    a, b = r["sys"]["ub"], r["sys"]["mb"]
    if a["hit"] and b["hit"] and a["tool"] == b["tool"] and not a["gate"]:
        e = (EQ["json string"](r, a["pay"], b["pay"]), EQ["python =="](r, a["pay"], b["pay"]), tol("hermes")(r, a["pay"], b["pay"]))
        if len(set(e)) > 1: print("  ", e, a["ok"], b["ok"], "| gptoss_r ok", r["sys"]["gptoss_r"]["ok"], r["sid"][-40:], canon(a["pay"])[:120], "||", canon(b["pay"])[:120])

print("== reweight clean Hermes rows to the F mix of config x complexity: check of the Router+Schema claim")
F = [r for r in D["hermes"] if r["stratum"] == "F"]; C = [r for r in F if r["clean"]]; X = [r for r in D["xlam"] if r["clean"]]; FX = [r for r in D["xlam"] if r["stratum"] == "F"]
def wts(C, F):
    key = lambda r: (r["config"], r["cx"]); n = collections.Counter(map(key, C)); t = collections.Counter(map(key, F)); miss = [k for k in t if k not in n]
    w = np.array([t[key(r)] / n[key(r)] for r in C], float); return w / w.mean(), n, t, miss
wh, nh, th, mh = wts(C, F); wx, nx, tx, mx = wts(X, FX)
print("   Hermes cells clean", dict(nh), "all F", dict(th), "missing", mh, "ess", round(wh.sum()**2/(wh**2).sum(), 1))
def wb(d, w, src, seed=0, n=10000):
    d = np.asarray(d, float); u, inv = np.unique(np.asarray(src), return_inverse=True); s = np.bincount(inv, weights=d*w); c = np.bincount(inv, weights=w); rng = np.random.default_rng(seed); ix = rng.integers(0, len(u), size=(n, len(u))); return s[ix].sum(1)/c[ix].sum(1), (d*w).sum()/w.sum()
def rsd(r, b, l):
    s = r["sys"][b]; use = not s["hit"] or s["gate"]; return 0.0 if use else float(s["ok"]) - float(r["sys"][l]["ok"])
for b in SC:
    o = []
    for l in LL:
        dh, ph = wb([rsd(r, b, l) for r in C], wh, [r["src"] for r in C]); dx, px = wb([rsd(r, b, l) for r in X], wx, [r["src"] for r in X], 1); m = 50*(dh+dx); o.append((l, 100*ph, 100*px, 50*(ph+px), np.percentile(m, 2.5), np.percentile(m, 97.5)))
    res[f"reweighted_rs|{b}"] = o; print("  ", b, "Hermes", f"{min(x[1] for x in o):+.1f}..{max(x[1] for x in o):+.1f}", "macro", f"{min(x[3] for x in o):+.1f}..{max(x[3] for x in o):+.1f}", "below0", sum(x[5] < 0 for x in o), "above0", sum(x[4] > 0 for x in o))
json.dump(res, open(OUT + "/c7_gates.json", "w"), indent=0, default=float)
