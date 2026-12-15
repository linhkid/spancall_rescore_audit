"""Like-for-like comparison of xLAM ID and unseen (clean all-scalar rows): strata, matched family, standardisation, tool clustering."""
import sys as _s; _s.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes"); from vlib import *  # noqa
import collections, pickle
tabs = pickle.load(open(OUT + "/tabs_f.pkl", "rb"))
rng = np.random.default_rng(7)
ID = [r for r in tabs["full_xlam_eval"] if r["clean"] and r["cx"] == "normal"]
UN = [r for r in tabs["full_xlam_test_ood_schema"] if r["clean"] and r["cx"] == "normal"]
METS = ("_com", "_fix", "_fix2", "_off")
NAME = {"_com": "committed-only as stored", "_fix": "+ zero-margin commits", "_fix2": "+ zero-margin + default repair", "_off": "official"}
res = {}
def cdiff(a, b, key, cl="cluster", B=10000):
    x = boot_matrix(b, key, rng, B, cl) - boot_matrix(a, key, rng, B, cl)
    return (wstat(b, key)[2] - wstat(a, key)[2],) + ci(x)
def show(lab, a, b):
    for bb in ("ub", "mb"):
        for m in METS:
            k = bb + m; d = cdiff(a, b, k); t = cdiff(a, b, k, "gold_tool")
            res[f"{lab}|{k}"] = dict(id=wstat(a, k), un=wstat(b, k), diff=d, tool_cluster=t)
            print(f"  {lab:44s} {bb} {NAME[m]:32s} ID {wstat(a,k)[0]}/{len(a)} = {wstat(a,k)[2]:.4f}  unseen {wstat(b,k)[0]}/{len(b)} = {wstat(b,k)[2]:.4f}  diff {100*d[0]:+.2f} [{100*d[1]:+.2f},{100*d[2]:+.2f}] source-clustered; [{100*t[1]:+.2f},{100*t[2]:+.2f}] tool-clustered")
print("=== 1. all clean scalar rows"); show("all clean scalar", ID, UN)
print("=== 2. tools with no required parameter only (the only kind present in unseen)")
opt = [r for r in ID if r["f"]["n_required"] == 0]; print("  unseen rows with a required parameter:", sum(r["f"]["n_required"] > 0 for r in UN), "ID rows kept", len(opt), "of", len(ID), "; ID rows with required params", len(ID) - len(opt))
show("no required parameter", opt, UN)
rq = [r for r in ID if r["f"]["n_required"] > 0]
print("  ID rows WITH a required parameter:", {b + m: round(wstat(rq, b + m)[2], 4) for b in ("ub", "mb") for m in METS}, "n", len(rq))
print("=== 3. by number of arguments that must be filled (non-default gold arguments)")
def bk(r): return min(r["f"]["n_need"], 3)
for lab, A in (("all ID", ID), ("ID no-required", opt)):
    for q in range(4):
        a, b = [r for r in A if bk(r) == q], [r for r in UN if bk(r) == q]
        print(f"  {lab:15s} need={'3+' if q == 3 else q}: n {len(a)} / {len(b)}  " + "  ".join(f"{k} {wstat(a,k)[2]:.3f}->{wstat(b,k)[2]:.3f} ({100*(wstat(b,k)[2]-wstat(a,k)[2]):+.1f})" for k in ("ub_com", "mb_com", "ub_fix", "mb_fix", "ub_fix2", "mb_fix2")))
print("=== 4. direct standardisation: unseen reweighted to the ID mix (and ID to the unseen mix) over cells need x params x mistyped default")
cell = lambda r: (min(r["f"]["n_need"], 3), min(r["f"]["n_params"], 4), int(r["f"]["mistyped_default"]))
def std(A, Bx, key, target):
    ca, cb = collections.defaultdict(list), collections.defaultdict(list)
    for r in A: ca[cell(r)].append(r[key])
    for r in Bx: cb[cell(r)].append(r[key])
    both = [c for c in ca if c in cb]
    w = {c: len((ca if target == "ID" else cb)[c]) for c in both}; W = sum(w.values())
    return sum(w[c] * (np.mean(cb[c]) - np.mean(ca[c])) for c in both) / W, W / sum(len(v) for v in (ca if target == "ID" else cb).values())
def resample(rows, cl):
    g = collections.defaultdict(list)
    for r in rows: g[r[cl]].append(r)
    ks = list(g); return lambda: [r for j in rng.integers(0, len(ks), len(ks)) for r in g[ks[j]]]
for lab, A in (("all ID", ID), ("ID no-required", opt)):
    for tg in ("ID", "unseen"):
        pts = {k: std(A, UN, k, tg) for k in [b + m for b in ("ub", "mb") for m in METS]}
        bs = {k: [] for k in pts}
        for cl, nm in (("cluster", "src"), ("gold_tool", "tool")):
            ra, ru = resample(A, cl), resample(UN, cl); acc = {k: [] for k in pts}
            for _ in range(1000):
                a, u = ra(), ru()
                for k in pts: acc[k].append(std(a, u, k, tg)[0])
            for k in pts: bs[k].append((nm,) + ci(np.array(acc[k])))
        for k, (p, cov) in pts.items():
            res[f"std|{lab}|{tg}|{k}"] = dict(diff=p, coverage=cov, ci=bs[k])
            print(f"  {lab:15s} weights={tg:6s} {k:8s} adjusted unseen-ID {100*p:+.2f} pp (cells cover {cov:.3f} of target rows) " + " ".join(f"{nm} [{100*lo:+.2f},{100*hi:+.2f}]" for nm, lo, hi in bs[k]))
dump("s6_adjust.json", res)
