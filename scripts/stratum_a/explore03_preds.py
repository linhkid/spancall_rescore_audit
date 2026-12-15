"""Exploration 3: raw prediction-file fields; SpanCall statuses/abstain reasons on stratum A by cohort;
what the prediction rows look like on r7 rows. Read-only; prints to stdout.
"""
import json
import re
import sys
from collections import Counter

sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts")
import rescore_lib as L  # noqa: E402

AUDIT = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit"
rows = [json.loads(l) for l in open(f"{AUDIT}/out/tier1_rows.jsonl", encoding="utf-8")]


def norm_reason(x):
    if x is None:
        return None
    x = str(x)
    x = re.sub(r"[:(].*$", "", x)
    return x


for split in L.TIER1:
    R = [r for r in rows if r["split"] == split]
    for k in ("ub", "mb"):
        pr = L.load_jsonl(L.RESULTS / L.SC_MODELS[k] / f"preds_{split}_twostep.jsonl")
        if k == "ub":
            print("=" * 100)
            print(split, k, "raw pred keys:", Counter(kk for p in pr for kk in p.keys()))
            ex = next(p for p, r in zip(pr, R) if r["cohort"] == "A_adv")
            print("  example A_adv pred:", json.dumps(ex, ensure_ascii=False)[:1500])
            ex = next(p for p, r in zip(pr, R) if r["cohort"] == "A_clean" and p.get("status") == "partial")
            print("  example A_clean partial pred:", json.dumps(ex, ensure_ascii=False)[:1500])
        assert [str(p["sample_id"]) for p in pr] == [r["sample_id"] for r in R]
        for coh in ("A_clean", "A_adv", "F_func"):
            sub = [(p, r) for p, r in zip(pr, R) if r["cohort"] == coh]
            print(f"  [{split} {k} {coh}] n={len(sub)} status:", Counter(p.get("status") for p, _ in sub).most_common(),
                  "| hit:", Counter(bool(p.get("hit")) for p, _ in sub).most_common())
            print("      abstain_reason (normalised):", Counter(norm_reason(p.get("abstain_reason")) for p, _ in sub).most_common(12))
    slug = L.LLM_SLUGS[0]
    lp = L.load_jsonl(L.RESULTS / "llm" / slug / f"{split}_preds.jsonl")
    print(split, slug, "n rows", len(lp), "raw pred keys:", Counter(kk for p in lp for kk in p.keys()))
    by = {str(p["sample_id"]): p for p in lp}
    ex = next(by[r["sample_id"]] for r in R if r["cohort"] == "A_adv")
    print("  example A_adv LLM pred:", json.dumps(ex, ensure_ascii=False)[:1200])
    # number of calls LLMs emit on A rows
    for slug in L.LLM_SLUGS:
        by = L.llm_preds_by_id(slug, split)
        for coh in ("A_clean", "A_adv"):
            sub = [by.get(r["sample_id"]) for r in R if r["cohort"] == coh]
            print(f"  [{L.LLM_SHORT[slug]} {coh}] missing preds:", sum(1 for p in sub if p is None),
                  "| n calls hist:", sorted(Counter(len((p or {}).get("calls") or []) for p in sub).items()))
