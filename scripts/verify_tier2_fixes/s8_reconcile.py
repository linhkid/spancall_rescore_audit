"""After reading the claims: T2 denominators, T4 pairing rules and case-only matching."""
import sys as _s; _s.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes"); from vlib import *  # noqa
import collections, pickle
tabs = pickle.load(open(OUT + "/tabs.pkl", "rb")); rng = np.random.default_rng(3)
print("=== T2: Hermes/xLAM unseen F rows whose gold tool occurs in the ID file")
for c in ("hermes", "xlam"):
    I, U = tabs[f"full_{c}_eval"], [r for r in tabs[f"full_{c}_test_ood_schema"] if r["stratum"] == "F"]
    for lab, S in (("any ID row (F or A)", {r["gold_tool"] for r in I}), ("ID stratum F rows", {r["gold_tool"] for r in I if r["stratum"] == "F"}), ("clean ID rows", {r["gold_tool"] for r in I if r["clean"]})):
        k = sum(r["gold_tool"] in S for r in U); print(f"  {c}: tools of {lab}: {k}/{len(U)} = {100*k/len(U):.2f}%")
I = {r["gold_tool"] for r in tabs["full_hermes_eval"]}; C = [r for r in tabs["full_hermes_test_ood_schema"] if r["clean"]]
ov, no = [r for r in C if r["gold_tool"] in I], [r for r in C if r["gold_tool"] not in I]
for lab, f in (("clean", lambda r: True), ("clean scalar", lambda r: r["cx"] == "normal"), ("clean complex", lambda r: r["cx"] == "complex")):
    a, b = [r for r in ov if f(r)], [r for r in no if f(r)]
    for k in ("ub_com", "mb_com", "ub_fix", "mb_fix"):
        s = boot_matrix(a, k, rng) - boot_matrix(b, k, rng); t = boot_matrix(a, k, rng, 10000, "gold_tool") - boot_matrix(b, k, rng, 10000, "gold_tool")
        print(f"  Hermes {lab:13s} {k}: tool in ID {wstat(a,k)[0]}/{len(a)} = {100*wstat(a,k)[2]:.1f}; not in ID {wstat(b,k)[0]}/{len(b)} = {100*wstat(b,k)[2]:.1f}; diff {100*(wstat(a,k)[2]-wstat(b,k)[2]):+.1f} src [{100*ci(s)[0]:+.1f},{100*ci(s)[1]:+.1f}] tool [{100*ci(t)[0]:+.1f},{100*ci(t)[1]:+.1f}]")
print("  clean rows / source examples / tools: in ID", len(ov), len({r['cluster'] for r in ov}), len({r['gold_tool'] for r in ov}), "| not in ID", len(no), len({r['cluster'] for r in no}), len({r['gold_tool'] for r in no}), "| complex share", sum(r['cx'] == 'complex' for r in ov), sum(r['cx'] == 'complex' for r in no))
print("=== T4: which pairing rule gives the claimed flip counts? (stratum F toggled rows)")
low = lambda s: str(s).lower(); sq = lambda s: "".join(str(s).lower().split()); col = lambda s: " ".join(str(s).lower().split())
J = lambda o: json.dumps(o, sort_keys=True, ensure_ascii=False, default=str)
for c in ("hermes", "xlam"):
    para = read_jsonl(f"{EVAL}/full_{c}_test_ood_para.jsonl"); T = tabs[f"full_{c}_test_ood_para"]
    P = [(sp, i, r) for sp in (f"full_{c}_eval", f"full_{c}_test_ood_schema") for i, r in enumerate(read_jsonl(f"{EVAL}/{sp}.jsonl"))]
    n = len(para); full = {(low(r["utterance"]), J(r["ground_truth_calls"])) for _, _, r in P}; fulls = {(sq(r["utterance"]), J(r["ground_truth_calls"])) for _, _, r in P}
    fj = {low(J({k: r[k] for k in ("utterance", "tools", "ground_truth_calls", "recent_context")})) for _, _, r in P}
    print(f"  {c}: message+gold equal up to letter case only {sum((low(r['utterance']), J(r['ground_truth_calls'])) in full for r in para)}/{n}; up to case and whitespace {sum((sq(r['utterance']), J(r['ground_truth_calls'])) in fulls for r in para)}/{n}; whole row (message, tools, gold, context) up to case only {sum(low(J({k: r[k] for k in ('utterance', 'tools', 'ground_truth_calls', 'recent_context')})) in fj for r in para)}/{n}")
    idk = lambda r: r["sample_id"][:-6] if r["sample_id"].endswith("::case") else r["sample_id"]
    rules = {
        "parent id, first row with that id": (lambda r: r["sample_id"], idk, "first"),
        "parent id, last row with that id": (lambda r: r["sample_id"], idk, "last"),
        "message (case/space-insens.), first": (lambda r: col(r["utterance"]), lambda r: col(r["utterance"]), "first"),
        "message (case/space-insens.), last": (lambda r: col(r["utterance"]), lambda r: col(r["utterance"]), "last"),
        "message+gold, first": (lambda r: (col(r["utterance"]), J(r["ground_truth_calls"])), lambda r: (col(r["utterance"]), J(r["ground_truth_calls"])), "first"),
        "message+gold, last": (lambda r: (col(r["utterance"]), J(r["ground_truth_calls"])), lambda r: (col(r["utterance"]), J(r["ground_truth_calls"])), "last"),
        "parent id+message+gold, first": (lambda r: (r["sample_id"], col(r["utterance"]), J(r["ground_truth_calls"])), lambda r: (idk(r), col(r["utterance"]), J(r["ground_truth_calls"])), "first"),
        "parent id+message+gold, last": (lambda r: (r["sample_id"], col(r["utterance"]), J(r["ground_truth_calls"])), lambda r: (idk(r), col(r["utterance"]), J(r["ground_truth_calls"])), "last"),
    }
    for lab, (kp, kt, how) in rules.items():
        D = {}
        for sp, i, r in P:
            k = kp(r)
            if how == "last" or k not in D: D[k] = (sp, i, r)
        o = []; wrongtools = 0; N = 0; ch = collections.Counter()
        for j, r in enumerate(para):
            m = D.get(kt(r))
            if m is None or T[j]["stratum"] != "F": continue
            N += 1; p = tabs[m[0]][m[1]]; wrongtools += J(m[2]["tools"]) != J(r["tools"])
            for k in ("ub_com", "mb_com", "ub_off", "mb_off"): ch[k] += T[j][k] != p[k]
        print(f"    {lab:38s} pairs {N}: committed ub {ch['ub_com']} mb {ch['mb_com']}; official ub {ch['ub_off']} mb {ch['mb_off']}; pairs whose tool list differs from the toggled row {wrongtools}")
