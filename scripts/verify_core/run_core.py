"""Headline table, routers, intervals, LLM share, tokens. Saves core_values.json."""
import sys, json, collections, time
sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_core")
from core_lib import *

B = 10000
t0 = time.time()
C = {c: Corpus(c) for c in CORPORA}
out = {"counts": {}, "systems": {}, "routers": {}, "pairwise": {}}

for c, D in C.items():
    cnt = {
        "F": D.n, "clusters_F": len(set(D.cluster)),
        "kinds": dict(collections.Counter(D.kind.tolist())),
        "leaked_all": int(D.leak.sum()), "leaked_strict_json": int(D.leak_strict.sum()),
        "leaked_by_kind": dict(collections.Counter(D.kind[D.leak].tolist())),
        "swap": int(D.swap.sum()), "swap_and_leaked": int((D.swap & D.leak).sum()),
        "ctx_has_gold_tool_call": int(D.ctx_has_gold_tool.sum()),
        "clean": int(D.clean.sum()), "clusters_clean": len({D.cluster[i] for i in np.flatnonzero(D.clean)}),
        "clean_by_kind": dict(collections.Counter(D.kind[D.clean].tolist())),
        "cx_F": dict(collections.Counter(D.cx.tolist())),
        "cx_clean": dict(collections.Counter(D.cx[D.clean].tolist())),
        "swap_gold_unresolved": D.swap_fail,
    }
    out["counts"][c] = cnt
    print(c, json.dumps(cnt))

# one set of bootstrap weights per (corpus, subset), shared by every system => paired
rng = np.random.default_rng(20261215)
subsets = {"F": lambda D: np.ones(D.n, bool), "clean": lambda D: D.clean,
           "clean_normal": lambda D: D.clean & (D.cx == "normal"),
           "clean_complex": lambda D: D.clean & (D.cx == "complex")}
BW = {(c, s): boot_weights(C[c].cluster, f(C[c]), B, rng) for c in CORPORA for s, f in subsets.items()}


def est(vals, s):
    """vals: {corpus: per-row array}. Returns hermes, xlam, macro with intervals."""
    pt, bs = {}, {}
    for c in CORPORA:
        idx, rc, k, W = BW[(c, s)]
        v = np.asarray(vals[c], float)
        pt[c] = float(v[idx].mean())
        bs[c] = boot_mean(v, idx, rc, k, W)
    pt["macro"] = (pt["hermes"] + pt["xlam"]) / 2
    bs["macro"] = (bs["hermes"] + bs["xlam"]) / 2
    return {k: {"est": pt[k], "ci": ci(bs[k])} for k in ["hermes", "xlam", "macro"]}


for m in list(BB) + LLMS:
    out["systems"][m] = {
        "official_F": est({c: D.off[m] for c, D in C.items()}, "F"),
        "committed_F": est({c: D.com[m] for c, D in C.items()}, "F"),
        "hit_F": est({c: D.hit[m] for c, D in C.items()}, "F"),
        "hit_clean": est({c: D.hit[m] for c, D in C.items()}, "clean"),
        "official_clean": est({c: D.off[m] for c, D in C.items()}, "clean"),
        "committed_clean": est({c: D.com[m] for c, D in C.items()}, "clean"),
        "committed_clean_normal": est({c: D.com[m] for c, D in C.items()}, "clean_normal"),
        "committed_clean_complex": est({c: D.com[m] for c, D in C.items()}, "clean_complex"),
        "n_correct": {c: {"official_F": int(D.off[m].sum()), "committed_F": int(D.com[m].sum()),
                          "committed_clean": int(D.com[m][D.clean].sum())} for c, D in C.items()},
    }

for b in BB:
    for m in LLMS:
        out["pairwise"][b + "-" + m] = {
            s: est({c: D.com[b].astype(int) - D.com[m].astype(int) for c, D in C.items()}, s) for s in subsets}
        for sr, nm in [(False, "router"), (True, "router_schema")]:
            rec = {}
            R, DIFF, SH = {}, {}, {}
            for c, D in C.items():
                to = D.to_llm(b, sr)
                R[c] = np.where(to, D.com[m], D.com[b])
                DIFF[c] = R[c].astype(int) - D.com[m].astype(int)
                SH[c] = to
            for s in subsets:
                rec[s] = {"exact": est(R, s), "diff": est(DIFF, s), "llm_share": est(SH, s)}
                tk = {}
                for c, D in C.items():
                    idx = BW[(c, s)][0]
                    tot = D.tok[m][idx].sum()
                    used = (D.tok[m][idx] * SH[c][idx]).sum()
                    tk[c] = {"llm_alone_tokens": float(tot), "router_tokens": float(used), "saving": float(1 - used / tot),
                             "mean_tokens_llm": float(tot / len(idx)), "mean_tokens_router": float(used / len(idx))}
                tk["macro_saving"] = (tk["hermes"]["saving"] + tk["xlam"]["saving"]) / 2
                tk["pooled_saving"] = 1 - (tk["hermes"]["router_tokens"] + tk["xlam"]["router_tokens"]) / (
                    tk["hermes"]["llm_alone_tokens"] + tk["xlam"]["llm_alone_tokens"])
                rec[s]["tokens"] = tk
            # same share / saving over all 1,735 rows (F + A)
            allr = {}
            for c, D in C.items():
                P, L = D.pred[b + "_all"], D.pred[m + "_all"]
                to = np.array([(not p["hit"]) or (sr and is_complex_tool(find_tool_schema(s_, p.get("tool_name"))))
                               for p, s_ in zip(P, D.all_samples)])
                tok = np.array([(p["features"]["prompt_tokens"] or 0) + (p["features"]["completion_tokens"] or 0) for p in L], float)
                allr[c] = {"n": len(P), "llm_share": float(to.mean()), "saving": float(1 - (tok * to).sum() / tok.sum()),
                           "tot": float(tok.sum()), "used": float((tok * to).sum())}
            allr["macro_share"] = (allr["hermes"]["llm_share"] + allr["xlam"]["llm_share"]) / 2
            allr["macro_saving"] = (allr["hermes"]["saving"] + allr["xlam"]["saving"]) / 2
            allr["pooled_saving"] = 1 - (allr["hermes"]["used"] + allr["xlam"]["used"]) / (allr["hermes"]["tot"] + allr["xlam"]["tot"])
            rec["all_rows_FA"] = allr
            out["routers"][b + "+" + m + "|" + nm] = rec

json.dump(out, open(OUT + "core_values.json", "w"), indent=1)

f = lambda e: "%5.1f" % (100 * e["est"])
fc = lambda e: "%+5.1f [%+5.1f,%+5.1f]" % (100 * e["est"], 100 * e["ci"][0], 100 * e["ci"][1])
tri = lambda d: "/".join(f(d[k]) for k in ["hermes", "xlam", "macro"])
print("\nSYSTEM           official_F          committed_F         committed_clean     clean_normal        clean_complex       hit_F   (hermes/xlam/macro)")
for m, r in out["systems"].items():
    print("%-12s" % SHORT.get(m, m), *[tri(r[k]) for k in ["official_F", "committed_F", "committed_clean", "committed_clean_normal", "committed_clean_complex", "hit_F"]], sep="  ")
for nm in ["router", "router_schema"]:
    for s in ["F", "clean"]:
        print("\n==", nm, s, " exact h/x/macro | diff to LLM: hermes | xlam | macro | LLM share h/x/m | token saving h/x/macro/pooled")
        for b in BB:
            for m in LLMS:
                r = out["routers"][b + "+" + m + "|" + nm][s]
                t = r["tokens"]
                print("%-2s+%-10s" % (b, SHORT[m]), tri(r["exact"]), "|", fc(r["diff"]["hermes"]), "|", fc(r["diff"]["xlam"]), "|", fc(r["diff"]["macro"]),
                      "|", tri(r["llm_share"]), "| %.1f/%.1f/%.1f/%.1f" % tuple(100 * x for x in [t["hermes"]["saving"], t["xlam"]["saving"], t["macro_saving"], t["pooled_saving"]]))
print("\n== SpanCall minus LLM, committed-only: F | clean (hermes; xlam; macro)")
for k, r in out["pairwise"].items():
    b, m = k.split("-", 1)
    print("%-2s-%-10s" % (b, SHORT[m]), "F", fc(r["F"]["hermes"]), fc(r["F"]["xlam"]), fc(r["F"]["macro"]), "| clean", fc(r["clean"]["hermes"]), fc(r["clean"]["xlam"]), fc(r["clean"]["macro"]))
print("sec", round(time.time() - t0, 1))
