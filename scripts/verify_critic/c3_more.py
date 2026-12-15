import sys; sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_critic")
from cload import *; from cload import _deep_equal
import collections
D = {"hermes": cached("fair_hermes_eval"), "xlam": cached("fair_xlam_eval")}
F = {c: [r for r in R if r["stratum"] == "F"] for c, R in D.items()}
C = {c: [r for r in R if r["clean"]] for c, R in F.items()}
res = {}
def ok(r, k, a="ok"): return float(r["sys"][k][a])

print("== 1. tool-count buckets on clean all-scalar xLAM rows")
X = [r for r in C["xlam"] if r["cx"] == "normal"]
B = {"1-2": [r for r in X if r["n_tools"] <= 2], "3-5": [r for r in X if 3 <= r["n_tools"] <= 5], "6-10": [r for r in X if r["n_tools"] >= 6]}
for nm, Y in B.items():
    print(f"  {nm}: n={len(Y)}", {k: round(100*np.mean([ok(r, k) for r in Y]), 1) for k in list(SC)+LL})
def two(Ya, Yb, k, n=10000, seed=0):
    rng = np.random.default_rng(seed); o = []
    def draws(Y):
        d = np.array([ok(r, k) for r in Y]); u, inv = np.unique([r["src"] for r in Y], return_inverse=True); s = np.bincount(inv, weights=d); c = np.bincount(inv).astype(float)
        ix = rng.integers(0, len(u), size=(n, len(u))); return s[ix].sum(1)/c[ix].sum(1)
    a, b = draws(Ya), draws(Yb); d = 100*(b-a)
    return 100*(np.mean([ok(r, k) for r in Yb])-np.mean([ok(r, k) for r in Ya])), np.percentile(d, 2.5), np.percentile(d, 97.5)
for k in list(SC)+["gemma_nr", "gptoss_r", "qwen_r"]:
    v = two(B["1-2"], B["6-10"], k); res[f"bucket_scalar|6-10 minus 1-2|{k}"] = v; print(f"  6-10 minus 1-2 {k}: {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]")

print("== 2. input length on Hermes F rows (LLM prompt tokens) and context length")
for c in D:
    for nm, S in (("F all", F[c]), ("F clean", C[c]), ("A", [r for r in D[c] if r["stratum"] == "A"])):
        t = np.array([[r["sys"][l]["tin"] for l in LL] for r in S]); ch = np.array([sum(len(str(x.get("key")))+len(str(x.get("value"))) for x in r["ctx"]) for r in S])
        print(f"  {c} {nm}: max prompt tokens over 6 LLMs {t.max()}, p95 {np.percentile(t,95):.0f}, median {np.median(t):.0f}; rows with any LLM prompt > 4096: {(t.max(1)>4096).sum()}, > 8192: {(t.max(1)>8192).sum()}; context chars max {ch.max()}, p95 {np.percentile(ch,95):.0f}")

print("== 3. leaked rows: structural classes, valid rows")
Lk = [r for r in F["hermes"] if r["leaked"]]
def last_reply_class(r):
    rep = [x for x in r["ctx"] if str(x["key"]).startswith("reply_")]
    idx = max(int(str(x["key"]).split("_")[1]) for x in rep); last = [c for c in r["calls"] if c[0] == f"reply_{idx}"]
    if not last: return "a"
    return "c" if any(n == r["gt"] and _deep_equal(a, r["ga"]) for _, n, a in last) else "b"
cl = collections.Counter(); byc = collections.defaultdict(list)
for r in Lk: k = last_reply_class(r); byc[k].append(r); cl[(k, r["kind"] == "swap")] += 1
print("  ", dict(cl))
NC = [r for r in byc["c"] if r["kind"] != "swap"]
import re as _re
ty = [r for r in NC if _re.search(r"\bthank", r["utt"], _re.I) and len(r["utt"].split()) < 30 and "?" not in r["utt"]]
print("  class c non-swap", len(NC), "of which utterance has thank, <30 words, no question mark:", len(ty))
for nm, S in (("class c non-swap", NC), ("of those without the thank-yous", [r for r in NC if r not in ty])):
    print("  ", nm, len(S), {k: round(100*np.mean([ok(r, k) for r in S]), 1) for k in list(SC)+LL})
print("   first 12 thank-you utterances:", [r["utt"][:80] for r in ty[:12]])
res["leak_classes"] = {str(k): v for k, v in cl.items()}

print("== 4. share of the official Hermes lead from leaked rows; leaked non-swap vs swap vs clean")
for b in SC:
    for l in LL:
        g = {nm: sum(ok(r, b, "corr")-ok(r, l, "corr") for r in S) for nm, S in (("leaked", Lk), ("unleaked swap", [r for r in F["hermes"] if r["kind"] == "swap" and not r["leaked"]]), ("clean", C["hermes"]))}
        print(f"   {b}-{l}: total {sum(g.values()):+.0f} rows = leaked {g['leaked']:+.0f}, unleaked swap {g['unleaked swap']:+.0f}, clean {g['clean']:+.0f}")

print("== 5. repeated currency request on all Hermes rows")
def is_cur(r): return r["gt"] and "currenc" in r["gt"].lower()
for st in ("F", "A"):
    S = [r for r in D["hermes"] if is_cur(r) and r["stratum"] == st]; print("  ", st, len(S), collections.Counter((r["gt"], r["kind"], r["cohort"], r["leaked"]) for r in S).most_common(8))
def rev(p, g):
    """two same-type gold values exchanged in the prediction"""
    if not isinstance(p, dict) or not g: return None
    ks = [k for k in g if k in p]
    for i, a in enumerate(ks):
        for b in ks[i+1:]:
            if not _deep_equal(g[a], g[b]) and _deep_equal(p[a], g[b]) and _deep_equal(p[b], g[a]): return (a, b)
    return None
print("== 6. committed calls in which two gold values are exchanged, by stratum and kind (benchmark gold)")
for c in D:
    for k in list(SC)+LL:
        ct = collections.Counter()
        for r in D[c]:
            s = r["sys"][k]
            if s["hit"] and s["tool"] == r["gt"] and rev(s["pay"], r["ga"]): ct[(r["stratum"], "swap row" if r["kind"] == "swap" else ("leaked" if r["leaked"] else "other"))] += 1
        print(f"  {c:7s}{k:11s}", dict(ct)); res[f"reversed|{c}|{k}"] = {str(a): b for a, b in ct.items()}
A = [r for r in D["hermes"] if r["stratum"] == "A"]
ex = [r for r in A if r["sys"]["ub"]["hit"] and r["sys"]["ub"]["tool"] == r["gt"] and rev(r["sys"]["ub"]["pay"], r["ga"])]
print("   ub reversed A rows: distinct utterances", len({r["utt"] for r in ex}), "gold tools", collections.Counter(r["gt"] for r in ex).most_common(5))
for r in ex[:4]: print("     ", r["utt"][:110], "| gold", r["ga"], "| ub", r["sys"]["ub"]["pay"], "| mb", r["sys"]["mb"]["pay"], "| gemma", r["sys"]["gemma_nr"]["pay"])

print("== 7. committed calls in which two parameters get the same value while gold differs (strings/numbers)")
for c in D:
    for k in list(SC)+LL:
        ct = collections.Counter()
        for r in D[c]:
            s = r["sys"][k]
            if not (s["hit"] and s["tool"] == r["gt"] and isinstance(s["pay"], dict)): continue
            ks = [a for a in r["ga"] if a in s["pay"] and isinstance(s["pay"][a], (str, int, float)) and not isinstance(s["pay"][a], bool)]
            if any(type(s["pay"][a]) == type(s["pay"][b]) and s["pay"][a] == s["pay"][b] and not _deep_equal(r["ga"][a], r["ga"][b]) for i, a in enumerate(ks) for b in ks[i+1:]): ct[r["stratum"]] += 1
        print(f"  {c:7s}{k:11s}", dict(ct)); res[f"dupvalue|{c}|{k}"] = dict(ct)
json.dump(res, open(OUT + "/c3_more.json", "w"), indent=0, default=float)
