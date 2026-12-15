import sys, json, collections
sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_core")
from core_lib import *
from core_lib import _deep_equal
C = {c: Corpus(c) for c in CORPORA}; B = 10000; RNG = np.random.default_rng(11); A = {}
SY = list(BB) + LLMS
pc = lambda x: "%.1f" % (100 * x)

def nest(d):
    if not isinstance(d, dict): return d
    out = {}
    for k, v in d.items():
        v = nest(v)
        if "." in k:
            cur = out; ps = k.split(".")
            for p in ps[:-1]:
                cur = cur.setdefault(p, {})
                if not isinstance(cur, dict): return d
            cur[ps[-1]] = v
        elif isinstance(v, dict) and isinstance(out.get(k), dict): out[k].update(v)
        else: out[k] = v
    return out
eq_nest = lambda g, p, s: payload_equal(g, p, s) or payload_equal(nest(g), nest(p), s)
def eq_subset(g, p, s):
    """gold arguments all matched; extra OPTIONAL arguments forgiven; dotted keys nested"""
    if eq_nest(g, p, s): return True
    if not isinstance(p, dict): return False
    g, p = nest(g), nest(p)
    req = {q.name.split(".")[0] for q in s.parameters if q.required}
    return all(k in p and _deep_equal(v, p[k]) for k, v in g.items()) and all(k not in req for k in p if k not in g)

def summary(name, com, mask, wt=None):
    """macro/h/x accuracy, SpanCall gap and router differences, optional row weights, cluster bootstrap."""
    W = {c: boot_weights(C[c].cluster, mask[c], B, RNG) for c in CORPORA}
    wt = wt or {c: np.ones(C[c].n) for c in CORPORA}
    def e(v):
        pt, bs = [], []
        for c in CORPORA:
            idx, rc, k, w = W[c]; x = v[c].astype(float)
            s = np.bincount(rc, weights=(x * wt[c])[idx], minlength=k); n = np.bincount(rc, weights=wt[c][idx], minlength=k)
            pt.append(s.sum() / n.sum()); bs.append((w @ s) / (w @ n))
        return pt + [sum(pt) / 2], [ci(bs[0]), ci(bs[1]), ci((bs[0] + bs[1]) / 2)]
    rec = {"acc": {m: e({c: com[c][m] for c in CORPORA})[0] for m in SY}}
    print("\n[%s] n=%s\n   " % (name, {c: int(mask[c].sum()) for c in CORPORA}) + "  ".join("%s %s" % (SHORT.get(m, m), "/".join(pc(x) for x in rec["acc"][m])) for m in SY))
    for tag in ["SpanCall", "Router", "Router+Schema"]:
        res = {}
        for b in BB:
            for m in LLMS:
                d = {}
                for c, D in C.items():
                    s = com[c][b] if tag == "SpanCall" else np.where(D.to_llm(b, tag == "Router+Schema"), com[c][m], com[c][b])
                    d[c] = s.astype(float) - com[c][m].astype(float)
                res[b + "+" + SHORT[m]] = e(d)
        rec[tag] = res; line = []
        for j, q in enumerate(["hermes", "xlam", "macro"]):
            v = {k: (r[0][j], r[1][j]) for k, r in res.items()}; hi = max(v, key=lambda k: v[k][0]); lo = min(v, key=lambda k: v[k][0])
            line.append("%s %+.1f..%+.1f (best %s [%+.1f,%+.1f]) pos %d sig+ %d sig- %d" % (q, 100 * v[lo][0], 100 * v[hi][0], hi, 100 * v[hi][1][0], 100 * v[hi][1][1],
                        sum(x[0] > 0 for x in v.values()), sum(x[1][0] > 0 for x in v.values()), sum(x[1][1] < 0 for x in v.values())))
        print("   %-14s - LLM: " % tag, " | ".join(line))
    A[name] = rec

clean = {c: D.clean for c, D in C.items()}; com0 = {c: D.com for c, D in C.items()}
for nm, eq in [("8a clean, dotted keys nested", eq_nest), ("8b clean, dotted nested + extra optional args forgiven", eq_subset)]:
    com = {c: {m: D.score(m, eq=eq) & D.hit[m] for m in SY} for c, D in C.items()}
    for c, D in C.items(): print(nm, c, "rows newly right:", {SHORT.get(m, m): int((com[c][m] & ~D.com[m] & D.clean).sum()) for m in SY})
    summary(nm, com, clean)

# post-stratified clean rows with intervals
bucket = lambda n: "1" if n <= 1 else "2" if n == 2 else "3-5" if n <= 5 else "6+"
def weights(keyf, target):
    w = {}
    for c, D in C.items():
        k = keyf(c, D); t = collections.Counter(k[target(D)].tolist()); s = collections.Counter(k[D.clean].tolist())
        miss = sum(v for q, v in t.items() if q not in s)
        if miss: print("   uncovered target rows", c, miss)
        w[c] = np.array([t[q] / s[q] if D.clean[i] else 0.0 for i, q in enumerate(k)])
    return w
cfg_cx = lambda c, D: np.array([str(r["metadata"].get("config")) + "|" + x for r, x in zip(D.raw, D.cx)])
cfg_cx_t = lambda c, D: np.array([str(r["metadata"].get("config")) + "|" + x + "|" + bucket(len(r["tools"])) for r, x in zip(D.raw, D.cx)])
allF = lambda D: np.ones(D.n, bool); nosw = lambda D: ~D.swap
summary("1b clean reweighted to the F mix of config x complexity", com0, clean, weights(cfg_cx, allF))
summary("1c clean reweighted to the non-swap F mix of config x complexity", com0, clean, weights(cfg_cx, nosw))
summary("1d clean reweighted to the F mix of config x complexity x tools", com0, clean, weights(cfg_cx_t, allF))

# who answers better on the rows SpanCall would keep under Router+Schema?
print("\nrows kept by SpanCall under Router+Schema (clean): SpanCall accuracy vs each LLM")
for c, D in C.items():
    for b in BB:
        k = D.clean & ~D.to_llm(b, True)
        print("  ", c, b, "n=%d" % k.sum(), "SpanCall", pc(D.com[b][k].mean()), {SHORT[m]: pc(D.com[m][k].mean()) for m in LLMS})

# leaked rows: what do the systems do there?
D = C["hermes"]; lk = D.leak & ~D.swap
print("\nhermes leaked non-swap n=%d: committed-only" % lk.sum(), {SHORT.get(m, m): pc(D.com[m][lk].mean()) for m in SY}); print("   hit rate", {SHORT.get(m, m): pc(D.hit[m][lk].mean()) for m in SY})
last = np.array([bool(cc) for cc in D.ctx_calls]);
def conv(i):
    T = {c["key"]: c["value"] for c in D.raw[i]["recent_context"]}
    rep = sorted((int(k.split("_")[1]), v) for k, v in T.items() if k.startswith("reply_")); n_turn = sum(k.startswith("turn_") for k in T)
    return rep, n_turn
# calls in reply order; the stored gold is the first one; does a DIFFERENT call come later, and does the conversation end with a call (= the answer to the final turn)?
st = collections.Counter(); grp = np.array(["-"] * D.n, dtype=object)
for i in np.flatnonzero(lk):
    rep, nt = conv(i); calls = []
    for j, v in rep:
        for x in TC.findall(v): calls.append((j, json.loads(x)))
    last_is_call = "<tool_call>" in rep[-1][1]
    gold_last = last_is_call and calls[-1][1].get("name") == D.gold_tool[i] and calls[-1][1].get("arguments") == D.gold[i]
    grp[i] = "answer to the final turn = gold" if gold_last else "final turn answered by a different call" if last_is_call else "final turn answered without a call"
    st[grp[i]] += 1
print("   what the source conversation did after the final user turn:", dict(st))
for g in st:
    k = grp == g; print("   %-42s n=%d" % (g, k.sum()), "committed-only", {SHORT.get(m, m): pc(D.com[m][k].mean()) for m in SY}, "hit", {SHORT.get(m, m): pc(D.hit[m][k].mean()) for m in SY})
L = json.load(open(OUT + "labels.json"))["leak"]; K = json.load(open(OUT + "sheet_KEY_do_not_open_before_labels.json"))
print("   my 30 labels vs this rule:", collections.Counter((L[k], grp[K[k]["row"]]) for k in L))
# clean + leaked rows whose final turn does ask for the gold call (they are still leaked)
k2 = {"hermes": D.clean | (grp == "answer to the final turn = gold"), "xlam": C["xlam"].clean}
summary("9 clean + leaked rows whose final turn asks for the gold", com0, k2)
json.dump(A, open(OUT + "attack2_values.json", "w"), indent=1, default=float)
np.save(OUT + "hermes_leak_group.npy", grp.astype(str))
