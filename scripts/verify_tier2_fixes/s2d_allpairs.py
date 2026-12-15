"""Flip rates over ALL paraphrase rows: parent = same id minus one '::case', same utterance (case/space-insensitive) and gold; closest tools."""
import sys as _s; _s.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes"); from vlib import *  # noqa
import collections, pickle
tabs = pickle.load(open(OUT + "/tabs.pkl", "rb")); res = {}
sq = lambda s: "".join(str(s).lower().split()); J = lambda o: json.dumps(o, sort_keys=True, ensure_ascii=False, default=str)
tot = collections.Counter()
for c in ("hermes", "xlam"):
    para = read_jsonl(f"{EVAL}/full_{c}_test_ood_para.jsonl"); by = collections.defaultdict(list)
    for sp in (f"full_{c}_eval", f"full_{c}_test_ood_schema"):
        for i, r in enumerate(read_jsonl(f"{EVAL}/{sp}.jsonl")): by[r["sample_id"]].append((sp, i, r))
    pairs = []; miss = 0
    for j, r in enumerate(para):
        m = [(0 if J(x["tools"]) == J(r["tools"]) and J(x["recent_context"]) == J(r["recent_context"]) else 1, sp, i) for sp, i, x in by[r["sample_id"][:-6]]
             if sq(x["utterance"]) == sq(r["utterance"]) and J(x["ground_truth_calls"]) == J(r["ground_truth_calls"])]
        if not m: miss += 1; continue
        _, sp, i = min(m); pairs.append((tabs[f"full_{c}_test_ood_para"][j], tabs[sp][i]))
    print(c, "paired", len(pairs), "of", len(para), "unpaired", miss)
    for lab, g in (("all", lambda t, p: True), ("F", lambda t, p: t["stratum"] == "F"), ("clean", lambda t, p: t["clean"])):
        for k in ("ub_com", "mb_com", "ub_off", "mb_off"):
            x = [(t[k], p[k]) for t, p in pairs if g(t, p)]; ch = sum(a != b for a, b in x)
            res[f"{c}|{lab}|{k}"] = dict(n=len(x), changed=ch, right_to_wrong=sum(p and not t for t, p in x), wrong_to_right=sum(t and not p for t, p in x))
            tot[(lab, k, "n")] += len(x); tot[(lab, k, "ch")] += ch
            print(f"  {c} {lab:6s} {k}: changed {ch}/{len(x)} = {100*ch/len(x):.2f}%  (right->wrong {res[f'{c}|{lab}|{k}']['right_to_wrong']}, wrong->right {res[f'{c}|{lab}|{k}']['wrong_to_right']})")
for lab in ("all", "F", "clean"):
    for k in ("ub_com", "mb_com", "ub_off", "mb_off"): print("  pooled", lab, k, f"{tot[(lab,k,'ch')]}/{tot[(lab,k,'n')]} = {100*tot[(lab,k,'ch')]/tot[(lab,k,'n')]:.2f}%")
dump("s2d_allpairs.json", res)
