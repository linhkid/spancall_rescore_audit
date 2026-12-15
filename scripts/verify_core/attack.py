"""Try to make the clean-row conclusion fail. Saves attack_values.json."""
import sys, json, collections, re, unicodedata
sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_core")
from core_lib import *

C = {c: Corpus(c) for c in CORPORA}
B = 10000
RNG = np.random.default_rng(7)
A = {}


def lower(x):
    if isinstance(x, str): return x.strip().lower()
    if isinstance(x, list): return [lower(v) for v in x]
    if isinstance(x, dict): return {k: lower(v) for k, v in x.items()}
    return x


def alnum(x):
    if isinstance(x, str):
        y = re.sub(r"[^0-9a-z]+", "", unicodedata.normalize("NFKD", x).lower())
        return y or x.strip().lower()
    if isinstance(x, list): return sorted((alnum(v) for v in x), key=lambda v: json.dumps(v, sort_keys=True, default=str))
    if isinstance(x, dict): return {k: alnum(v) for k, v in x.items()}
    return x


eq_lower = lambda g, p, s: payload_equal(lower(g), lower(p), s)
eq_alnum = lambda g, p, s: payload_equal(alnum(g), alnum(p), s) or payload_equal(g, p, s) or eq_lower(g, p, s)


def table(name, com, mask, show=True, boot=True):
    """com[c][m]: per-row 0/1; mask[c]: rows kept. Prints h/x/macro and the tightest LLM-minus-SpanCall macro gap."""
    rec = {"n": {c: int(mask[c].sum()) for c in CORPORA}, "acc": {}, "gap": {}}
    for m in list(BB) + LLMS:
        v = [float(com[c][m][mask[c]].mean()) for c in CORPORA]
        rec["acc"][m] = v + [sum(v) / 2]
    W = {c: boot_weights(C[c].cluster, mask[c], B, RNG) for c in CORPORA} if boot else None
    best = None
    for b in BB:
        for m in LLMS:
            d = {c: com[c][m].astype(float) - com[c][b].astype(float) for c in CORPORA}
            g = [float(d[c][mask[c]].mean()) for c in CORPORA]
            e = {"hermes": g[0], "xlam": g[1], "macro": sum(g) / 2}
            if boot:
                bs = {c: boot_mean(d[c], *W[c]) for c in CORPORA}
                e["ci_hermes"], e["ci_xlam"], e["ci_macro"] = ci(bs["hermes"]), ci(bs["xlam"]), ci((bs["hermes"] + bs["xlam"]) / 2)
            rec["gap"][b + "|" + m] = e
    for k in ["hermes", "xlam", "macro"]:
        bk = min(rec["gap"], key=lambda q: rec["gap"][q][k])
        rec["tightest_" + k] = [bk, rec["gap"][bk][k], rec["gap"][bk].get("ci_" + k)]
    # router + schema against the LLM alone on the same rows
    rr = {}
    for sr in (False, True):
        for b in BB:
            for m in LLMS:
                d = {}
                for c, D in C.items():
                    to = D.to_llm(b, sr)
                    d[c] = np.where(to, com[c][m], com[c][b]).astype(float) - com[c][m].astype(float)
                g = [float(d[c][mask[c]].mean()) for c in CORPORA]
                e = {"hermes": g[0], "xlam": g[1], "macro": sum(g) / 2}
                if boot:
                    bs = {c: boot_mean(d[c], *W[c]) for c in CORPORA}
                    e["ci_hermes"], e["ci_xlam"], e["ci_macro"] = ci(bs["hermes"]), ci(bs["xlam"]), ci((bs["hermes"] + bs["xlam"]) / 2)
                rr[("RS" if sr else "R") + "|" + b + "|" + m] = e
    rec["router_diff"] = rr
    A[name] = rec
    if show:
        s = "  ".join("%s %.1f/%.1f/%.1f" % (SHORT.get(m, m), *[100 * x for x in rec["acc"][m]]) for m in list(BB) + LLMS)
        print("\n[%s] n=%s\n  %s" % (name, rec["n"], s))
        t = rec["tightest_macro"]
        f = lambda t: "%+.1f%s (%s)" % (100 * t[1], "" if t[2] is None else " [%+.1f,%+.1f]" % (100 * t[2][0], 100 * t[2][1]), t[0].replace(t[0].split("|")[1], SHORT[t[0].split("|")[1]]))
        print("  tightest LLM - SpanCall: macro", f(rec["tightest_macro"]), "| hermes", f(rec["tightest_hermes"]), "| xlam", f(rec["tightest_xlam"]))
        for tag in ("R", "RS"):
            ks = [k for k in rr if k.split("|")[0] == tag]
            out = []
            for q in ["hermes", "xlam", "macro"]:
                hi = max(ks, key=lambda k: rr[k][q]); lo = min(ks, key=lambda k: rr[k][q])
                cc = rr[hi].get("ci_" + q)
                npos = sum(rr[k][q] > 0 for k in ks); nsig = sum((rr[k].get("ci_" + q) or [0])[0] > 0 for k in ks)
                nneg = sum((rr[k].get("ci_" + q) or [0, 0])[1] < 0 for k in ks)
                out.append("%s %+.1f..%+.1f best[%+.1f,%+.1f] >0:%d sig>0:%d sig<0:%d" % (q, 100 * rr[lo][q], 100 * rr[hi][q], 100 * cc[0], 100 * cc[1], npos, nsig, nneg) if cc else q)
            print("  %s minus LLM over 12 pairs: " % {"R": "Router", "RS": "Router+Schema"}[tag], " | ".join(out))
    return rec


com0 = {c: D.com for c, D in C.items()}
clean = {c: D.clean for c, D in C.items()}
table("0 clean, as defined", com0, clean)

# ---- 1. composition of the clean subset ------------------------------------------------
print("\n#### 1. composition")
bucket = lambda n: "1" if n <= 1 else "2" if n == 2 else "3-5" if n <= 5 else "6+"
attr = {}
for c, D in C.items():
    a = {
        "config": np.array([r["metadata"].get("config") for r in D.raw]),
        "n_tools": np.array([bucket(len(r["tools"])) for r in D.raw]),
        "ulen": np.array([len(r["utterance"].split()) for r in D.raw]),
        "nargs": np.array([len(g) for g in D.gold]),
    }
    attr[c] = a
    grp = {"F": np.ones(D.n, bool), "leaked non-swap": D.leak & ~D.swap, "clean": D.clean}
    for g, mk in grp.items():
        if not mk.any(): continue
        dist = lambda v: {k: round(100 * n / mk.sum(), 1) for k, n in sorted(collections.Counter(v[mk].tolist()).items())}
        print(c, "%-15s n=%d" % (g, mk.sum()), "config", dist(a["config"]), "tools", dist(a["n_tools"]), "complex %.1f%%" % (100 * (D.cx[mk] == "complex").mean()),
              "utterance words median %d" % np.median(a["ulen"][mk]), "gold args mean %.2f" % a["nargs"][mk].mean())
D = C["hermes"]; a = attr["hermes"]
print("Hermes clean by config (committed-only)")
for cfg in sorted(set(a["config"])):
    for cxn in ["normal", "complex"]:
        mk = D.clean & (a["config"] == cfg) & (D.cx == cxn)
        if mk.sum(): print("  %-26s %-8s n=%3d" % (cfg, cxn, mk.sum()), " ".join("%s %.1f" % (SHORT.get(m, m), 100 * D.com[m][mk].mean()) for m in D.systems))
for c, D in C.items():
    print(c, "clean by number of tools")
    for t in ["1", "2", "3-5", "6+"]:
        mk = D.clean & (attr[c]["n_tools"] == t)
        if mk.sum(): print("  tools %-4s n=%3d" % (t, mk.sum()), " ".join("%s %.1f" % (SHORT.get(m, m), 100 * D.com[m][mk].mean()) for m in D.systems))

# post-stratification: weight clean rows to the mix of all F rows
print("\npost-stratified clean (weights = F mix / clean mix)")
for label, keyf in {
    "config x complexity": lambda c, D, a: [x + "|" + y for x, y in zip(a["config"], D.cx)],
    "config x complexity x tools": lambda c, D, a: [x + "|" + y + "|" + z for x, y, z in zip(a["config"], D.cx, a["n_tools"])],
    "config x length tercile": lambda c, D, a: [x + "|" + str(int(np.searchsorted(np.percentile(a["ulen"], [33.3, 66.7]), l))) for x, l in zip(a["config"], a["ulen"])],
}.items():
    res = {}
    cov = {}
    for c, D in C.items():
        k = np.array(keyf(c, D, attr[c]))
        tgt = collections.Counter(k.tolist()); src = collections.Counter(k[D.clean].tolist())
        w = np.array([tgt[x] / src[x] if (cl and src[x]) else 0.0 for x, cl in zip(k, D.clean)])
        cov[c] = sum(tgt[x] for x in src) / D.n
        for m in D.systems: res.setdefault(m, []).append(float((w * D.com[m]).sum() / w.sum()))
    A["poststrat " + label] = {"acc": {m: v + [sum(v) / 2] for m, v in res.items()}, "coverage": cov}
    print("  %-30s coverage of F %s" % (label, {k: round(v, 3) for k, v in cov.items()}), " ".join("%s %.1f/%.1f/%.1f" % (SHORT.get(m, m), 100 * v[0], 100 * v[1], 50 * sum(v)) for m, v in res.items()))

# ---- 2. swap rows kept, scored against the swapped gold --------------------------------
print("\n#### 2. swap rows against the swapped gold")
com_sw = {}
for c, D in C.items():
    g2 = [b if b is not None else a for a, b in zip(D.gold, D.gold_swapped)]
    com_sw[c] = {m: D.score(m, gold=g2) & D.hit[m] for m in D.systems}
    for nm, mk in {"all swap": D.swap, "swap without context": D.swap & ~D.leak, "swap with leaked context": D.swap & D.leak}.items():
        if mk.sum():
            print(c, "%-25s n=%d" % (nm, mk.sum()), "stored gold:", " ".join("%s %.1f" % (SHORT.get(m, m), 100 * D.com[m][mk].mean()) for m in D.systems),
                  "\n        swapped gold:", " ".join("%s %.1f" % (SHORT.get(m, m), 100 * com_sw[c][m][mk].mean()) for m in D.systems))
table("2a clean + all swap rows (swapped gold)", com_sw, {c: D.clean | D.swap for c, D in C.items()})
table("2b clean + unleaked swap rows (swapped gold)", com_sw, {c: ~D.leak for c, D in C.items()})
table("2c clean + unleaked swap rows (STORED gold)", com0, {c: ~D.leak for c, D in C.items()})
table("2d all F, swap rows on swapped gold", com_sw, {c: np.ones(D.n, bool) for c, D in C.items()})

# ---- 3. duplicated ids -------------------------------------------------------------------
print("\n#### 3. duplicates")
first, last = {}, {}
for c, D in C.items():
    f = np.zeros(D.n, bool); l = np.zeros(D.n, bool); seen = {}
    for i, s in enumerate(D.sid):
        if s not in seen: f[i] = True
        seen[s] = i
    l[list(seen.values())] = True
    cnt = collections.Counter(D.sid)
    once = np.array([cnt[s] == 1 for s in D.sid])
    first[c], last[c] = f, l
    print(c, "F rows", D.n, "unique ids", int(f.sum()), "clean duplicates (extra rows)", int((D.clean & ~f).sum()), "ids occurring once", int(once.sum()))
    # one row per source example
    seen2 = set(); o = np.zeros(D.n, bool)
    for i, s in enumerate(D.cluster):
        if D.clean[i] and s not in seen2: o[i] = True; seen2.add(s)
    D.one_per = o
table("3a clean, first copy of each id", com0, {c: D.clean & first[c] for c, D in C.items()})
table("3b clean, last copy of each id", com0, {c: D.clean & last[c] for c, D in C.items()}, show=False)
table("3c clean, one row per source example", com0, {c: D.one_per for c, D in C.items()})

# ---- 4. lenient string comparison ----------------------------------------------------------
print("\n#### 4. lenient comparison")
com_l = {c: {m: D.score(m, eq=eq_lower) & D.hit[m] for m in D.systems} for c, D in C.items()}
com_a = {c: {m: D.score(m, eq=eq_alnum) & D.hit[m] for m in D.systems} for c, D in C.items()}
table("4a clean, case-insensitive", com_l, clean)
table("4b clean, case/punctuation/space/list-order-insensitive", com_a, clean)

# ---- 5. rows where SpanCall abstained removed ------------------------------------------------
print("\n#### 5. SpanCall abstentions removed")
for b in BB:
    table("5 clean, only rows %s committed" % b, com0, {c: D.clean & D.hit[b] for c, D in C.items()})
    table("5s clean, only rows %s committed on an all-scalar tool" % b, com0, {c: D.clean & D.hit[b] & ~D.ptool_cx[b] for c, D in C.items()})

# ---- 6. other slices and more generous credit to SpanCall --------------------------------------
print("\n#### 6. other slices / generous credit")
table("6a clean natural rows only", com0, {c: D.clean & (D.kind == "natural") for c, D in C.items()})
table("6b clean normal (all-scalar gold) only", com0, {c: D.clean & (D.cx == "normal") for c, D in C.items()})
table("6c clean normal, gold tool all-scalar", com0, {c: D.clean & (D.cx == "normal") & np.array([not is_complex_tool(s) for s in D.schema]) for c, D in C.items()})
com_gen = {}
for c, D in C.items():
    com_gen[c] = dict(D.com)
    for b in BB:  # credit payloads AND partial payloads of calls that were never committed
        com_gen[c][b] = np.array([match(g, t, s, {"tool_name": p.get("tool_name"), "payload": p.get("payload") or p.get("payload_partial")})
                                  for g, t, s, p in zip(D.gold, D.gold_tool, D.schema, D.pred[b])])
table("6d clean, SpanCall also credited for uncommitted and partial payloads", com_gen, clean)
for c in ["hermes"]:
    D = C[c]
    for cfg in ["glaive_func_calling", "func_calling", "func_calling_singleturn"]:
        mk = D.clean & (attr[c]["config"] == cfg)
        print("  hermes clean config %-25s n=%d" % (cfg, mk.sum()), " ".join("%s %.1f" % (SHORT.get(m, m), 100 * D.com[m][mk].mean()) for m in D.systems))

# ---- 7. could ANY acceptance threshold make the router win on clean rows? ------------------------
print("\n#### 7. best acceptance threshold chosen on the test rows themselves (upper bound)")
th = {}
for b in BB:
    for field in ["confidence", "joint_margin"]:
        for sr in (False, True):
            for m in LLMS:
                cand = sorted({float(p[field] or 0) for D in C.values() for p, k in zip(D.pred[b], D.clean) if k and p["hit"]})
                cand = cand[:: max(1, len(cand) // 400)] + [float("inf")]
                best = None
                for q in cand:
                    d, share = [], []
                    for c, D in C.items():
                        conf = np.array([float(p[field] or 0) for p in D.pred[b]])
                        to = D.to_llm(b, sr) | (conf < q)
                        d.append((np.where(to, D.com[m], D.com[b]).astype(float) - D.com[m])[D.clean].mean()); share.append(to[D.clean].mean())
                    e = (sum(d) / 2, sum(share) / 2, q, d)
                    if best is None or e[0] > best[0]: best = e
                th["|".join([b, field, "RS" if sr else "R", m])] = {"macro_gain": best[0], "llm_share": best[1], "thr": best[2], "hermes": float(best[3][0]), "xlam": float(best[3][1])}
A["7 thresholds"] = th
for k, v in th.items():
    print("  %-45s best macro gain %+.2f (hermes %+.2f, xlam %+.2f) with the LLM answering %.1f%% of rows" % (k.replace(k.split("|")[-1], SHORT[k.split("|")[-1]]), 100 * v["macro_gain"], 100 * v["hermes"], 100 * v["xlam"], 100 * v["llm_share"]))
json.dump(A, open(OUT + "attack_values.json", "w"), indent=1, default=float)
