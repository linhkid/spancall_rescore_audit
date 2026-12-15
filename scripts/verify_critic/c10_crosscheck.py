import csv, collections, statistics as st
B = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/out/final/"
rd = lambda f: list(csv.DictReader(open(B + f)))
f = float
print("== selective_insample.csv"); R = rd("selective_insample.csv"); print("  sets", sorted({r["set"] for r in R}), "modes", sorted({r["mode"] for r in R}), "thresholds", sorted({f(r["threshold"]) for r in R}))
for s in sorted({r["set"] for r in R}):
    for m in sorted({r["mode"] for r in R}):
        for t in (0.0, 0.8, 0.9, 0.98, 0.99):
            for c in ("hermes", "xlam"):
                for b in ("ub", "mb"):
                    X = [r for r in R if r["set"] == s and r["mode"] == m and abs(f(r["threshold"]) - t) < 1e-9 and r["corpus"] == c and r["backbone"] == b]
                    if X and m != "router": print(f"  {s:20s}{m:14s}t={t:<5} {c:7s}{b} {min(f(x['diff_pp']) for x in X):+.2f}..{max(f(x['diff_pp']) for x in X):+.2f} below0 {sum(f(x['hi'])<0 for x in X)} above0 {sum(f(x['lo'])>0 for x in X)} maxhi {max(f(x['hi']) for x in X):+.2f} minhi {min(f(x['hi']) for x in X):+.2f} minlo {min(f(x['lo']) for x in X):+.2f} save {min(f(x['token_saving_pct']) for x in X):.0f}-{max(f(x['token_saving_pct']) for x in X):.0f} mean {st.mean(f(x['token_saving_pct']) for x in X):.1f} share {st.mean(f(x['llm_share_pct']) for x in X):.0f}")
print("== router_economics.csv"); R = rd("router_economics.csv"); print("  subsets", sorted({r["subset"] for r in R}))
for m in sorted({r["mode"] for r in R}):
    for s in sorted({r["subset"] for r in R}):
        for b in ("ub", "mb"):
            o = {}
            for c in ("hermes", "xlam"):
                X = [r for r in R if r["mode"] == m and r["subset"] == s and r["backbone"] == b and r["corpus"] == c]
                if X: o[c] = X; print(f"  {m:14s}{s:10s}{b} {c:7s} n={X[0]['n']} diff {min(f(x['acc_diff_pp']) for x in X):+.1f}..{max(f(x['acc_diff_pp']) for x in X):+.1f} share {min(f(x['llm_share_pct']) for x in X):.1f}-{max(f(x['llm_share_pct']) for x in X):.1f} save {min(f(x['token_saving_pct']) for x in X):.1f}-{max(f(x['token_saving_pct']) for x in X):.1f}")
            if len(o) == 2:
                d = {x["llm"]: f(x["acc_diff_pp"]) for x in o["hermes"]}; e = {x["llm"]: f(x["acc_diff_pp"]) for x in o["xlam"]}; m2 = [(d[k] + e[k]) / 2 for k in d]
                hs = {x["llm"]: (f(x["tokens_llm_only"]), f(x["tokens_router"])) for x in o["hermes"]}; xs = {x["llm"]: (f(x["tokens_llm_only"]), f(x["tokens_router"])) for x in o["xlam"]}
                ms = [100 * (1 - (hs[k][1] + xs[k][1]) / (hs[k][0] + xs[k][0])) for k in hs]; print(f"      macro diff {min(m2):+.1f}..{max(m2):+.1f}; tokens saved, macro {min(ms):.1f}-{max(ms):.1f}")
print("== headline diffs"); R = rd("headline_diffs_D1_D3.csv"); print("  variants", sorted({r["variant"] for r in R}), "definitions", sorted({r["definition"] for r in R}), "families", sorted({r["family"] for r in R}))
print("== stratum A wrong-call diffs by cohort"); R = rd("stratum_a_wrongcall_diffs.csv")
for c in ("hermes", "xlam"):
    for co in sorted({r["cohort"] for r in R}):
        for oc in ("wrong", "correct"):
            for b in ("ub", "mb"):
                X = [r for r in R if r["corpus"] == c and r["cohort"] == co and r["outcome"] == oc and r["A"] == b]
                if X: print(f"  {c:7s}{co:8s}{oc:8s}{b} {min(f(x['diff_pp']) for x in X):+.1f}..{max(f(x['diff_pp']) for x in X):+.1f} below0 {sum(f(x['hi'])<0 for x in X)} above0 {sum(f(x['lo'])>0 for x in X)}")
