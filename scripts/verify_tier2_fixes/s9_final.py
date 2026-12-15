"""Final pairing for T4 (closest parent among same-id rows) and robustness of the multi-argument gap."""
import sys as _s; _s.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes"); from vlib import *  # noqa
import collections, pickle
ok = SchemaValidator._type_ok
tabs = pickle.load(open(OUT + "/tabs_f.pkl", "rb")); rng = np.random.default_rng(5)
sq = lambda s: "".join(str(s).lower().split()); J = lambda o: json.dumps(o, sort_keys=True, ensure_ascii=False, default=str)
def plist(t):  # parameter order with object leaves folded back to their root
    o = []
    for p in t["parameters"]:
        n = p["name"].split(".")[0]
        if not o or o[-1] != n: o.append(n)
    return t["name"], o
print("=== T4 final pairing: same parent id, message and gold; identical tools+context, else identical tool/parameter order after folding flattened objects")
for c in ("hermes", "xlam"):
    para = read_jsonl(f"{EVAL}/full_{c}_test_ood_para.jsonl"); T = tabs[f"full_{c}_test_ood_para"]; by = collections.defaultdict(list)
    for sp in (f"full_{c}_eval", f"full_{c}_test_ood_schema"):
        for i, r in enumerate(read_jsonl(f"{EVAL}/{sp}.jsonl")): by[r["sample_id"]].append((sp, i, r))
    lv = collections.Counter(); ch = collections.Counter(); wr = collections.Counter(); N = 0; amb = 0; firstdiff = 0
    for j, r in enumerate(para):
        if T[j]["stratum"] != "F": continue
        cand = [(sp, i, x) for sp, i, x in by[r["sample_id"][:-6]] if sq(x["utterance"]) == sq(r["utterance"]) and J(x["ground_truth_calls"]) == J(r["ground_truth_calls"])]
        def score(x):
            if J(x["tools"]) == J(r["tools"]) and J(x["recent_context"]) == J(r["recent_context"]): return 0
            same = [plist(t) for t in x["tools"]] == [plist(t) for t in r["tools"]]
            return (1 if J(x["recent_context"]) == J(r["recent_context"]) else 2) if same else (3 if J(x["recent_context"]) == J(r["recent_context"]) else 4)
        s = sorted((score(x), k) for k, (sp, i, x) in enumerate(cand)); lv[s[0][0]] += 1; amb += len(s) > 1 and s[0][0] == s[1][0]
        sp, i, x = cand[s[0][1]]; p = tabs[sp][i]; N += 1
        f = by[r["sample_id"][:-6]][0]; firstdiff += (f[0], f[1]) != (sp, i)
        for k in ("ub_com", "mb_com", "ub_off", "mb_off"): ch[k] += p[k] != T[j][k]; wr[k + "_r2w"] += p[k] and not T[j][k]; wr[k + "_w2r"] += T[j][k] and not p[k]
    print(f"  {c}: pairs {N}; match level {dict(lv)} (0 = identical tools and context; 1 = same order, one object parameter stored un-flattened); ambiguous {amb}; toggled rows whose true parent is NOT the first row with that id {firstdiff}")
    print("    changed:", {k: f"{v}/{N} = {100*v/N:.2f}%" for k, v in ch.items()}, "\n    direction:", dict(wr))
print("=== robustness of the xLAM multi-argument gap (clean scalar rows)")
samp = {sp: load_samples(f"{EVAL}/{sp}.jsonl")[0] for sp in ("full_xlam_eval", "full_xlam_test_ood_schema")}
sets = {}
for nm, sp in (("ID", "full_xlam_eval"), ("UN", "full_xlam_test_ood_schema")):
    X = [r for r in tabs[sp] if r["clean"] and r["cx"] == "normal"]
    for r in X:
        sc = find_tool_schema(samp[sp][r["i"]], r["gold_tool"]); ps = {p.name: p for p in sc.parameters}
        r["legal"] = all(k not in ps or ok(ps[k], v) for k, v in r["gold"].items()) and all(p.default is None or ok(p, p.default) for p in sc.parameters)
    sets[nm] = X
def line(lab, a, b, ks=("ub_com", "mb_com", "ub_fix", "mb_fix")):
    for k in ks:
        s = boot_matrix(b, k, rng) - boot_matrix(a, k, rng); t = boot_matrix(b, k, rng, 10000, "gold_tool") - boot_matrix(a, k, rng, 10000, "gold_tool")
        print(f"  {lab:60s} {k}: {wstat(a,k)[0]}/{len(a)} = {wstat(a,k)[2]:.3f} -> {wstat(b,k)[0]}/{len(b)} = {wstat(b,k)[2]:.3f}  {100*(wstat(b,k)[2]-wstat(a,k)[2]):+.1f} src [{100*ci(s)[0]:+.1f},{100*ci(s)[1]:+.1f}] tool [{100*ci(t)[0]:+.1f},{100*ci(t)[1]:+.1f}]")
A, B = sets["ID"], sets["UN"]
print("  rows on tools without any schema type defect:", sum(r["legal"] for r in A), "of", len(A), "ID;", sum(r["legal"] for r in B), "of", len(B), "unseen")
for q, f in (("0-1 args to fill", lambda r: r["f"]["n_need"] <= 1), ("2+ args to fill", lambda r: r["f"]["n_need"] >= 2)):
    line("no schema type defect, " + q, [r for r in A if r["legal"] and f(r)], [r for r in B if r["legal"] and f(r)])
for q, f in (("1 gold arg", lambda r: r["f"]["n_gold"] == 1), ("2 gold args", lambda r: r["f"]["n_gold"] == 2), ("3+ gold args", lambda r: r["f"]["n_gold"] >= 3)):
    line("by raw number of gold arguments, " + q, [r for r in A if f(r)], [r for r in B if f(r)], ("ub_fix", "mb_fix"))
line("natural rows only (no case/shuffle variants), 0-1 args", [r for r in A if r["kind"] == "natural" and r["f"]["n_need"] <= 1], [r for r in B if r["kind"] == "natural" and r["f"]["n_need"] <= 1], ("ub_fix", "mb_fix"))
line("natural rows only (no case/shuffle variants), 2+ args", [r for r in A if r["kind"] == "natural" and r["f"]["n_need"] >= 2], [r for r in B if r["kind"] == "natural" and r["f"]["n_need"] >= 2], ("ub_fix", "mb_fix"))
