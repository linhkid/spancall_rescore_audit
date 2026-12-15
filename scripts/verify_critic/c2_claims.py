import sys; sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_critic")
from cload import *; from cload import _deep_equal
D = {"hermes": cached("fair_hermes_eval"), "xlam": cached("fair_xlam_eval")}
F = {c: [r for r in R if r["stratum"] == "F"] for c, R in D.items()}
C = {c: [r for r in R if r["clean"]] for c, R in F.items()}
res = {}
def ok(r, k, a="ok"): return float(r["sys"][k][a])
def rt(r, b, l, mode):
    s = r["sys"][b]
    use = (not s["hit"]) or (mode == "rs" and s["gate"])
    return use, float(r["sys"][l]["ok"] if use else s["ok"])
def macro_boot(dh, sh, dx, sx, n=10000, seed=0):
    def draws(d, s, seed):
        d = np.asarray(d, float); u, inv = np.unique(np.asarray(s), return_inverse=True)
        a = np.bincount(inv, weights=d); c = np.bincount(inv).astype(float); rng = np.random.default_rng(seed); m = len(u); o = np.empty(n)
        for i in range(0, n, 500):
            ix = rng.integers(0, m, size=(500, m)); o[i:i+500] = a[ix].sum(1) / c[ix].sum(1)
        return o
    o = (draws(dh, sh, seed) + draws(dx, sx, seed + 1)) / 2
    return 50 * (np.mean(dh) + np.mean(dx)), 100 * np.percentile(o, 2.5), 100 * np.percentile(o, 97.5)

print("== param F1 (paper definition), all F vs clean F")
def pf1(X, k):
    g = sum(r["ng"] for r in X); p = sum(r["sys"][k]["np"] for r in X); c = sum(r["sys"][k]["nc"] for r in X)
    P, Rr = c / p, c / g; return 2 * P * Rr / (P + Rr)
for nm, S in (("allF", F), ("clean", C)):
    for k in list(SC) + LL:
        h, x = pf1(S["hermes"], k), pf1(S["xlam"], k); res[f"pF1|{nm}|{k}"] = (h, x, (h + x) / 2)
        print(f"  {nm:6s}{k:11s} H {h:.3f} X {x:.3f} macro {(h+x)/2:.3f}")

print("== clean macro accuracy per system")
for k in list(SC) + LL:
    h, x = [100 * np.mean([ok(r, k) for r in C[c]]) for c in ("hermes", "xlam")]
    res[f"cleanacc|{k}"] = (h, x, (h + x) / 2); print(f"  {k:11s} H {h:.1f} X {x:.1f} macro {(h+x)/2:.1f}")

print("== backbone contrast ub-mb and reasoning contrasts")
for nm, S in (("allF", F), ("clean", C)):
    for a, b in (("ub", "mb"), ("gemma_r", "gemma_nr"), ("gptoss_r", "gptoss_low"), ("qwen_r", "qwen_nr")):
        ds = {}
        for c in ("hermes", "xlam"):
            d = [ok(r, a) - ok(r, b) for r in S[c]]; ds[c] = (d, [r["src"] for r in S[c]]); v = boot(*ds[c]); res[f"contrast|{nm}|{a}-{b}|{c}"] = v
            print(f"  {nm:6s}{a}-{b:11s}{c:7s} {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]")
        v = macro_boot(*ds["hermes"], *ds["xlam"]); res[f"contrast|{nm}|{a}-{b}|macro"] = v; print(f"  {nm:6s}{a}-{b:11s}macro   {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]")

print("== SpanCall - LLM by complexity on clean rows")
for c in C:
    for cx in ("normal", "complex"):
        X = [r for r in C[c] if r["cx"] == cx]; src = [r["src"] for r in X]
        for b in SC:
            vs = [boot([ok(r, b) - ok(r, l) for r in X], src) for l in LL]
            res[f"cx|{c}|{cx}|{b}"] = dict(zip(LL, vs))
            print(f"  {c:7s}{cx:8s}n={len(X):4d} {b}: {min(v[0] for v in vs):+.1f}..{max(v[0] for v in vs):+.1f}; below0 {sum(v[2]<0 for v in vs)}/6 above0 {sum(v[1]>0 for v in vs)}/6; closest", max(zip(LL, vs), key=lambda t: t[1][0]))

print("== Routers on clean rows: absolute, scalar, complex, share, tokens")
for mode in ("router", "rs"):
    for b in SC:
        for l in LL:
            o = {}
            for c in C:
                X = C[c]; a = [rt(r, b, l, mode) for r in X]; acc = 100 * np.mean([t[1] for t in a]); la = 100 * np.mean([ok(r, l) for r in X])
                tk = sum(r["sys"][l]["tin"] + r["sys"][l]["tout"] for r in X); tu = sum(r["sys"][l]["tin"] + r["sys"][l]["tout"] for r, t in zip(X, a) if t[0])
                cxs = {}
                for cx in ("normal", "complex"):
                    ix = [i for i, r in enumerate(X) if r["cx"] == cx]
                    cxs[cx] = (100 * np.mean([a[i][1] for i in ix]), 100 * np.mean([ok(X[i], l) for i in ix]))
                o[c] = (acc, la, 100 * np.mean([t[0] for t in a]), 100 * (1 - tu / tk), cxs)
            res[f"route|{mode}|{b}|{l}"] = o
            print(f"  {mode:6s} {b} {l:11s} H {o['hermes'][0]:.1f} (LLM {o['hermes'][1]:.1f}) X {o['xlam'][0]:.1f} (LLM {o['xlam'][1]:.1f}) macro {(o['hermes'][0]+o['xlam'][0])/2:.1f} vs {(o['hermes'][1]+o['xlam'][1])/2:.1f} | H nrm {o['hermes'][4]['normal'][0]:.1f}/{o['hermes'][4]['normal'][1]:.1f} cmp {o['hermes'][4]['complex'][0]:.1f}/{o['hermes'][4]['complex'][1]:.1f} | X nrm {o['xlam'][4]['normal'][0]:.1f}/{o['xlam'][4]['normal'][1]:.1f} cmp {o['xlam'][4]['complex'][0]:.1f}/{o['xlam'][4]['complex'][1]:.1f} | share {o['hermes'][2]:.0f}/{o['xlam'][2]:.0f} save {o['hermes'][3]:.0f}/{o['xlam'][3]:.0f}")
print("== xLAM all-scalar clean rows, Router+Schema minus LLM")
for c in C:
    X = [r for r in C[c] if r["cx"] == "normal"]; src = [r["src"] for r in X]
    for b in SC:
        for mode in ("router", "rs"):
            vs = [boot([rt(r, b, l, mode)[1] - ok(r, l) for r in X], src) for l in LL]; res[f"route_scalar|{c}|{b}|{mode}"] = dict(zip(LL, vs))
            print(f"  {c:7s}{b} {mode:6s} {min(v[0] for v in vs):+.1f}..{max(v[0] for v in vs):+.1f} below0 {sum(v[2]<0 for v in vs)}/6 above0 {sum(v[1]>0 for v in vs)}/6")

print("== tool accuracy when committed")
for nm, S in (("allF", F), ("clean", C)):
    for k in list(SC) + LL:
        t = []
        for c in ("hermes", "xlam"):
            X = [r for r in S[c] if r["sys"][k]["hit"]]; g = sum(r["sys"][k]["tool"] == r["gt"] for r in X); t.append((g, len(X), 100 * g / len(X)))
        res[f"toolacc|{nm}|{k}"] = t; print(f"  {nm:6s}{k:11s} H {t[0][0]}/{t[0][1]}={t[0][2]:.2f} X {t[1][0]}/{t[1][1]}={t[1][2]:.2f}")

print("== tool count buckets, clean rows")
for c in C:
    for lo, hi in ((1, 2), (3, 5), (6, 10)):
        X = [r for r in C[c] if lo <= r["n_tools"] <= hi]
        if not X: continue
        v = {k: 100 * np.mean([ok(r, k) for r in X]) for k in list(SC) + LL}
        rs = [100 * np.mean([rt(r, b, l, "rs")[1] for r in X]) for b in SC for l in LL]
        res[f"bucket|{c}|{lo}-{hi}"] = (len(X), v); print(f"  {c:7s}{lo}-{hi} n={len(X):4d} ub {v['ub']:.1f} mb {v['mb']:.1f} LLM {min(v[l] for l in LL):.1f}-{max(v[l] for l in LL):.1f} R+S {min(rs):.1f}-{max(rs):.1f}; complex share {100*np.mean([r['cx']=='complex' for r in X]):.0f}%")

print("== refusal sweep at the paper's thresholds, committed-only")
for c in C:
    for nm, S in (("allF", F), ("clean", C)):
        for b in SC:
            H = [r["sys"][b] for r in S[c] if r["sys"][b]["hit"]]; base = np.mean([h["ok"] for h in H]); line = f"  {c:7s}{nm:6s}{b} hits {len(H)} P@hit {base:.3f}"
            for tc, tm in ((0, .2), (.7, 0), (.8, 0), (.9, 0)):
                drop = [h for h in H if h["conf"] < tc or h["margin"] < tm]; kp = [h for h in H if not (h["conf"] < tc or h["margin"] < tm)]
                good = sum(h["ok"] for h in drop); bad = len(drop) - good; ph = np.mean([h["ok"] for h in kp])
                res[f"sweep|{c}|{nm}|{b}|{tc}|{tm}"] = (len(drop), good, bad, ph); line += f" | c{tc} m{tm}: drop {len(drop)} ok {good} bad {bad} r {bad/max(good,1):.2f} P {ph:.3f}"
            print(line)
json.dump(res, open(OUT + "/c2_claims.json", "w"), indent=0, default=float)
