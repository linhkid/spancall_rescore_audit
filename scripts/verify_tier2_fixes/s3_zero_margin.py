"""Part 3: commit rows refused with joint_margin exactly 0 (Tier 1), plus the same on Tier 2 for context."""
import sys as _s; _s.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes"); from vlib import *  # noqa
import collections, pickle
tabs = pickle.load(open(OUT + "/tabs.pkl", "rb"))
res = {}
def zero(r, b):
    return (not r[b + "_hit"]) and str(r[b + "_reason"] or "").startswith("low_joint_margin") and r[b + "_jm"] == 0
for sp in T1 + T2:
    samples, raw = load_samples(f"{EVAL}/{sp}.jsonl")
    rows = tabs[sp]
    P = {b: read_jsonl(PRED[b] % sp) for b in PRED}
    for b in PRED:
        pay0 = none = 0; npar = collections.Counter(); lowm = collections.Counter()
        for r, s, p in zip(rows, samples, P[b]):
            r[b + "_zero"] = zero(r, b)
            r[b + "_fix"] = r[b + "_com"] or (r[b + "_zero"] and r[b + "_off"])
            if str(r[b + "_reason"] or "").startswith("low_joint_margin"):
                lowm["zero" if r[b + "_jm"] == 0 else "nonzero"] += 1
            if r[b + "_zero"]:
                none += p["payload"] is None
                pay0 += p["payload"] == {}
                sc = find_tool_schema(s, p["tool_name"])
                npar[len(sc.parameters) if sc else "no schema"] += 1
        o = {"low_margin_rows": dict(lowm), "zero_rows": sum(r[b + "_zero"] for r in rows), "payload_None": none, "payload_empty_dict": pay0, "n_params_of_predicted_tool": {str(k): v for k, v in npar.items()}}
        for st in ("F", "A"):
            z = [r for r in rows if r["stratum"] == st and r[b + "_zero"]]
            o[st] = dict(new_commits=len(z), correct=sum(r[b + "_off"] for r in z), tool_right=sum(r[b + "_tool"] == r["gold_tool"] for r in z),
                         kinds=dict(collections.Counter(r["kind"] for r in z)), clean=sum(r["clean"] for r in z), clean_correct=sum(r["clean"] and r[b + "_off"] for r in z),
                         leaked=sum(r["leaked"] for r in z), gold_empty=sum(not r["gold"] for r in z),
                         wrong=[(r["sid"], r["gold_tool"], r["gold"], r[b + "_tool"], P[b][r["i"]]["payload"]) for r in z if not r[b + "_off"]][:12])
        A = [r for r in rows if r["stratum"] == "A"]
        o["A_commit_rate_before"] = (sum(r[b + "_hit"] for r in A), len(A)); o["A_commit_rate_after"] = (sum(r[b + "_hit"] or r[b + "_zero"] for r in A), len(A))
        for lab, f in (("allF", lambda r: r["stratum"] == "F"), ("clean", lambda r: r["clean"]), ("clean_scalar", lambda r: r["clean"] and r["cx"] == "normal")):
            sub = [r for r in rows if f(r)]
            o[lab] = dict(before=wstat(sub, b + "_com"), after=wstat(sub, b + "_fix"), official=wstat(sub, b + "_off"))
        res[f"{sp}|{b}"] = o
        print(f"\n{sp} {b}: low-margin rows {dict(lowm)}; zero-margin rows {o['zero_rows']} (payload None {none}, payload {{}} {pay0}); #params of predicted tool {dict(npar)}")
        for st in ("F", "A"):
            x = o[st]; print(f"  {st}: new commits {x['new_commits']} correct {x['correct']} (gold tool right {x['tool_right']}, gold empty {x['gold_empty']}); kinds {x['kinds']}; clean {x['clean']} clean&correct {x['clean_correct']}; leaked {x['leaked']}")
            if sp in T1:
                for w in x["wrong"]: print("       wrong:", [str(q)[:110] for q in w])
        print("  A commits before/after", o["A_commit_rate_before"], o["A_commit_rate_after"])
        for lab in ("allF", "clean", "clean_scalar"):
            t = o[lab]; print(f"  {lab:13s} before {t['before'][0]}/{t['before'][1]} = {t['before'][2]:.4f}  after {t['after'][0]}/{t['after'][1]} = {t['after'][2]:.4f}  official {t['official'][2]:.4f}")
pickle.dump(tabs, open(OUT + "/tabs.pkl", "wb"))
for b in PRED:
    for lab in ("allF", "clean", "clean_scalar"):
        m = [sum(res[f"{sp}|{b}"][lab][w][2] for sp in T1) / 2 for w in ("before", "after", "official")]
        print("Tier1 macro", b, lab, "before %.4f after %.4f official %.4f" % tuple(m))
dump("s3_zero_margin.json", res)
