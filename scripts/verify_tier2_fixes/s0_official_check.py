"""Does my official exact equal the repository's ToolCallEvaluator on stratum F?"""
import sys as _s; _s.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes"); from vlib import *  # noqa
import pickle
tabs = pickle.load(open(OUT + "/tabs.pkl", "rb"))
for sp in T1 + T2:
    samples, raw = load_samples(f"{EVAL}/{sp}.jsonl")
    for b in PRED:
        m = ToolCallEvaluator().evaluate(samples, read_jsonl(PRED[b] % sp))
        F = [r for r in tabs[sp] if r["stratum"] == "F"]
        mine = sum(r[b + "_off"] for r in F) / len(F)
        s = m.metrics_by_stratum["F"]
        rep = {k: v for k, v in s.items() if "exact" in k or "hit" in k}
        print(sp, b, "mine", round(mine, 6), "repo", {k: round(v, 6) if isinstance(v, float) else v for k, v in rep.items()})
