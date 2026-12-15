"""Corrected case-insensitive comparison, per-config routers, committed-row comparison, lenient counts for C5."""
import sys, json, re, unicodedata
from types import SimpleNamespace as NS
sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_core")
from core_lib import *
C = {c: Corpus(c) for c in CORPORA}; SY = list(BB) + LLMS; RNG = np.random.default_rng(3); A = {}
def lower(x):
    if isinstance(x, str): return x.strip().lower()
    if isinstance(x, list): return [lower(v) for v in x]
    if isinstance(x, dict): return {k: lower(v) for k, v in x.items()}
    return x
def alnum(x):
    if isinstance(x, str): return re.sub(r"[^0-9a-z]+", "", unicodedata.normalize("NFKD", x).lower()) or x.strip().lower()
    if isinstance(x, list): return sorted((alnum(v) for v in x), key=lambda v: json.dumps(v, sort_keys=True, default=str))
    if isinstance(x, dict): return {k: alnum(v) for k, v in x.items()}
    return x
def norm_eq(f):
    # the schema default is normalised as well, otherwise filling a default creates a false mismatch
    return lambda g, p, s: payload_equal(g, p, s) or payload_equal(f(g), f(p), NS(parameters=[NS(name=q.name, required=q.required, default=f(q.default)) for q in s.parameters]))
def rep(name, com, mask):
    W = {c: boot_weights(C[c].cluster, mask[c], 10000, RNG) for c in CORPORA}; rec = {}
    print("\n[%s] n=%s" % (name, {c: int(mask[c].sum()) for c in CORPORA})); print("   " + "  ".join("%s %s" % (SHORT.get(m, m), "/".join("%.1f" % (100 * x) for x in (lambda v: v + [sum(v) / 2])([com[c][m][mask[c]].mean() for c in CORPORA]))) for m in SY))
    for tag in ["SpanCall", "Router", "Router+Schema"]:
        for b in BB:
            L = []
            for q in ["hermes", "xlam", "macro"]:
                r = []
                for m in LLMS:
                    x, p = [], []
                    for c in (CORPORA if q == "macro" else [q]):
                        D = C[c]; s = com[c][b] if tag == "SpanCall" else np.where(D.to_llm(b, tag == "Router+Schema"), com[c][m], com[c][b]); d = s.astype(float) - com[c][m].astype(float)
                        x.append(boot_mean(d, *W[c])); p.append(d[mask[c]].mean())
                    r.append((float(np.mean(p)),) + ci(sum(x) / len(x)))
                L.append("%s %+.1f..%+.1f below0 %d above0 %d" % (q, 100 * min(t[0] for t in r), 100 * max(t[0] for t in r), sum(t[2] < 0 for t in r), sum(t[1] > 0 for t in r))); rec[tag + "|" + b + "|" + q] = r
            print("   %-13s %s - LLM (6 LLMs): " % (tag, b), " | ".join(L))
    A[name] = rec
clean = {c: D.clean for c, D in C.items()}; com0 = {c: D.com for c, D in C.items()}
rep("0 clean", com0, clean)
for nm, f in [("4a case-insensitive (fixed)", lower), ("4b case/punctuation/space/list-order-insensitive (fixed)", alnum)]:
    eq = norm_eq(f); com = {c: {m: D.score(m, eq=eq) & D.hit[m] for m in SY} for c, D in C.items()}
    assert all((com[c][m] >= D.com[m]).all() for c, D in C.items() for m in SY), "lenient scoring must not lose rows"
    print("\nrows newly right", nm, {c: {SHORT.get(m, m): int((com[c][m] & ~D.com[m] & D.clean).sum()) for m in SY} for c, D in C.items()}); rep(nm, com, clean)
for b in BB: rep("5 clean rows where %s committed" % b, com0, {c: D.clean & D.hit[b] for c, D in C.items()})
print("\nHermes clean by config: Router and Router+Schema minus LLM")
D = C["hermes"]; cfg = np.array([r["metadata"]["config"] for r in D.raw])
for g in ["glaive_func_calling", "func_calling", "func_calling_singleturn"]:
    mk = D.clean & (cfg == g); w = boot_weights(D.cluster, mk, 10000, RNG)
    for b in BB:
        for sr in (False, True):
            r = []
            for m in LLMS:
                d = np.where(D.to_llm(b, sr), D.com[m], D.com[b]).astype(float) - D.com[m]; r.append((d[mk].mean(),) + ci(boot_mean(d, *w)))
            print("   %-24s n=%d %s %-13s %+.1f..%+.1f below0 %d above0 %d of 6 | LLM share %.1f%%" % (g, mk.sum(), b, "Router+Schema" if sr else "Router", 100 * min(x[0] for x in r), 100 * max(x[0] for x in r), sum(x[2] < 0 for x in r), sum(x[1] > 0 for x in r), 100 * D.to_llm(b, sr)[mk].mean()))
A2 = json.load(open(OUT + "attack2_values.json"))
print("\nRouter+Schema on xLAM per backbone under the other variants (from attack2):")
for k, v in A2.items():
    for b in BB:
        for j, q in enumerate(["hermes", "xlam", "macro"]):
            r = [(x[0][j], x[1][j]) for n, x in v["Router+Schema"].items() if n.startswith(b + "+")]
            print("   %-62s %s %-6s %+.1f..%+.1f below0 %d above0 %d" % (k, b, q, 100 * min(x[0] for x in r), 100 * max(x[0] for x in r), sum(x[1][1] < 0 for x in r), sum(x[1][0] > 0 for x in r)))
json.dump(A, open(OUT + "attack3_values.json", "w"), indent=1, default=float)
