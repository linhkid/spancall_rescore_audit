"""Stress the strata result; check how unseen the unseen tools are; training siblings of ID rows; tool frequency."""
import sys as _s; _s.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes"); from vlib import *  # noqa
import collections, difflib, pickle
tabs = pickle.load(open(OUT + "/tabs_f.pkl", "rb")); rng = np.random.default_rng(11); res = {}
ID = [r for r in tabs["full_xlam_eval"] if r["clean"] and r["cx"] == "normal"]; UN = [r for r in tabs["full_xlam_test_ood_schema"] if r["clean"] and r["cx"] == "normal"]
opt = [r for r in ID if r["f"]["n_required"] == 0]
def d(a, b, k, cl):
    x = boot_matrix(b, k, rng, 10000, cl) - boot_matrix(a, k, rng, 10000, cl); return 100 * (wstat(b, k)[2] - wstat(a, k)[2]), 100 * ci(x)[0], 100 * ci(x)[1]
print("=== strata with both cluster levels")
for lab, A in (("all ID", ID), ("ID no-required", opt)):
    for q, f in (("<=1", lambda r: r["f"]["n_need"] <= 1), ("2", lambda r: r["f"]["n_need"] == 2), ("3+", lambda r: r["f"]["n_need"] >= 3), ("2+", lambda r: r["f"]["n_need"] >= 2)):
        a, b = [r for r in A if f(r)], [r for r in UN if f(r)]
        for k in ("ub_com", "mb_com", "ub_fix", "mb_fix", "ub_fix2", "mb_fix2"):
            s, t = d(a, b, k, "cluster"), d(a, b, k, "gold_tool"); res[f"{lab}|{q}|{k}"] = dict(id=wstat(a, k), un=wstat(b, k), src=s, tool=t)
            print(f"  {lab:15s} need {q:3s} {k:8s} {wstat(a,k)[0]}/{len(a)} ({len({r['gold_tool'] for r in a})} tools) {wstat(a,k)[2]:.3f} -> {wstat(b,k)[0]}/{len(b)} ({len({r['gold_tool'] for r in b})} tools) {wstat(b,k)[2]:.3f}  diff {s[0]:+.1f} src [{s[1]:+.1f},{s[2]:+.1f}] tool [{t[1]:+.1f},{t[2]:+.1f}]")
print("=== tool-macro accuracy (each gold tool counts once)")
for k in ("ub_com", "mb_com", "ub_fix", "mb_fix"):
    m = []
    for X in (ID, UN):
        g = collections.defaultdict(list)
        for r in X: g[r["gold_tool"]].append(r[k])
        m.append(np.mean([np.mean(v) for v in g.values()]))
    print(f"  {k} ID {m[0]:.4f} unseen {m[1]:.4f} diff {100*(m[1]-m[0]):+.2f}"); res["toolmacro|" + k] = m
print("=== share of rows needing at most one argument: ID %.3f (%d/%d), unseen %.3f (%d/%d)" % (sum(r["f"]["n_need"] <= 1 for r in ID)/len(ID), sum(r["f"]["n_need"] <= 1 for r in ID), len(ID), sum(r["f"]["n_need"] <= 1 for r in UN)/len(UN), sum(r["f"]["n_need"] <= 1 for r in UN), len(UN)))
print("=== tool frequency in the unfiltered source splits")
rid, run = read_jsonl(f"{RAW}/xlam_eval.jsonl"), read_jsonl(f"{RAW}/xlam_test_ood_schema.jsonl")
def complex_tool(r):
    t = next((t for t in r["tools"] if t["name"] == r["ground_truth_calls"][0]["tool_name"]), None)
    return t is not None and (bool(t.get("object_paths")) or any(str(p["param_type"]).lower() in ("array", "object") for p in t["parameters"]))
for lab, X in (("ID (10% hold-out of training groups)", rid), ("unseen (whole groups)", run)):
    c = collections.Counter(r["ground_truth_calls"][0]["tool_name"] for r in X); v = sorted(c.values(), reverse=True)
    ct = {}
    for r in X: ct.setdefault(r["ground_truth_calls"][0]["tool_name"], complex_tool(r))
    nreq = sum(any(p["required"] for t in r["tools"] if t["name"] == r["ground_truth_calls"][0]["tool_name"] for p in t["parameters"]) for r in X)
    print(f"  {lab}: rows {len(X)}, gold tools {len(c)}, rows per tool max {v[0]} median {np.median(v):.0f}; tools with an array/object parameter {sum(ct.values())}/{len(ct)}; rows whose gold tool has a required parameter {nreq}/{len(X)}")
    res[lab] = dict(rows=len(X), tools=len(c), max=v[0], median=float(np.median(v)), complex_tools=sum(ct.values()), req_rows=nreq)
print("=== do ID rows have siblings outside the ID file (i.e. in the training pool they were held out from)?")
for c in ("xlam", "hermes"):
    R = read_jsonl(f"{RAW}/{c}_eval.jsonl"); kinds = collections.defaultdict(set)
    for r in R: kinds[cluster_of(r["sample_id"])].add(kind_of(r))
    E = [r for r in tabs[f"full_{c}_eval"] if r["clean"]]
    aug = [r for r in E if r["kind"] != "natural"]; nat = [r for r in E if r["kind"] == "natural"]
    o1 = sum("natural" not in kinds[r["cluster"]] for r in aug); o2 = sum("r7" not in kinds[r["cluster"]] for r in E)
    print(f"  {c}: clean ID rows {len(E)}; augmented rows whose natural parent is not in the ID split {o1}/{len(aug)}; rows whose r7 sibling (made for every example) is not in the ID split {o2}/{len(E)} = {o2/len(E):.3f}")
    res["siblings|" + c] = dict(clean=len(E), aug=len(aug), parent_missing=o1, r7_missing=o2)
print("=== how unseen are the gold tools? (xLAM and Hermes, clean F rows of the unseen file)")
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
for c in ("xlam", "hermes"):
    rid = read_jsonl(f"{RAW}/{c}_eval.jsonl"); un = read_jsonl(f"{EVAL}/full_{c}_test_ood_schema.jsonl"); tab = tabs[f"full_{c}_test_ood_schema"]
    goldID = {}; cand = set()
    for r in rid:
        gs = {g["tool_name"] for g in r["ground_truth_calls"]}
        for t in r["tools"]:
            sig = (tuple(sorted(p["name"] for p in t["parameters"])))
            if t["name"] in gs: goldID.setdefault(t["name"], (sig, t["description"]))
            cand.add(t["name"])
    sigs = {v[0] for v in goldID.values() if len(v[0]) >= 2}; desc = {norm(v[1]) for v in goldID.values() if v[1]}; names = {norm(n) for n in goldID}; lst = sorted(names)
    memo = {}
    def near(n):
        if n not in memo: memo[n] = bool(difflib.get_close_matches(norm(n), lst, n=1, cutoff=0.85))
        return memo[n]
    cnt = collections.Counter(); acc = collections.defaultdict(list); N = 0
    for r, t in zip(un, tab):
        if not t["clean"]: continue
        N += 1; g = next(x for x in r["tools"] if x["name"] == t["gold_tool"]); s = tuple(sorted(p["name"] for p in g["parameters"]))
        fl = {"gold name is a gold tool of the unfiltered ID split": t["gold_tool"] in goldID, "name appears as any candidate tool in the unfiltered ID split": t["gold_tool"] in cand,
              "near-identical name (ratio>=0.85) to an ID gold tool": near(t["gold_tool"]), "same parameter names (2+) as an ID gold tool": s in sigs, "identical description to an ID gold tool": norm(g["description"]) in desc}
        for k, v in fl.items():
            cnt[k] += v; acc[(k, v)].append((t["ub_com"], t["mb_com"]))
    for k in fl:
        y, n = acc[(k, True)], acc[(k, False)]
        a = lambda z, j: f"{np.mean([q[j] for q in z]):.3f}" if z else "n/a"
        print(f"  {c}: {k}: {cnt[k]}/{N} = {cnt[k]/N:.3f}; ub {a(y,0)} vs {a(n,0)}, mb {a(y,1)} vs {a(n,1)}"); res[f"{c}|{k}"] = (cnt[k], N)
dump("s7_unseenness.json", res)
