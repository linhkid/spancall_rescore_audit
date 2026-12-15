"""Exploration 2: tier1_rows.jsonl stratum-A rows - sanity check that the first-pass numbers and the paper's
false_hit_on_A are reproduced from the per-row table, and a first look at statuses / reasons.
Read-only. Prints to stdout.
"""
import json
from collections import Counter

AUDIT = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit"
SYS = ["ub", "mb", "gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]

rows = [json.loads(l) for l in open(f"{AUDIT}/out/tier1_rows.jsonl", encoding="utf-8")]
print("rows", len(rows), Counter((r["corpus"], r["stratum"]) for r in rows))


def rate(rs, s, key):
    return sum(1 for r in rs if r["sys"][s].get(key)) / len(rs)


# --- check of the first-pass numbers given in the task (stratum F)
for corpus in ("hermes", "xlam"):
    R = [r for r in rows if r["corpus"] == corpus]
    F = [r for r in R if r["stratum"] == "F"]
    A = [r for r in R if r["stratum"] == "A"]
    print(f"\n== {corpus} F={len(F)} A={len(A)} cohorts={Counter(r['cohort'] for r in R)} A kinds={Counter(r['kind'] for r in A)}")
    for label, rs, key in [
        ("F official", F, "correct"), ("F committed-only", F, "ok"), ("F strict", F, "ok_strict"),
        ("A commit rate, row-aligned (hit)", A, "hit"),
    ]:
        print(f"  {label:36s} n={len(rs):5d} " + " ".join(f"{s}={100*rate(rs, s, key):.1f}" for s in SYS))
    # official false_hit_A uses off_hit for SpanCall
    print("  A official false_hit_A (off_hit)      n=%d " % len(A) + " ".join(
        f"{s}={sum(1 for r in A if r['sys'][s].get('off_hit', r['sys'][s]['hit']))/len(A):.6f}" for s in SYS))
    if corpus == "hermes":
        leaked = [r for r in F if r["ctx_has_gold_call"]]
        clean = [r for r in F if not r["ctx_has_gold_call"] and r["kind"] != "swap"]
        print("  F leaked n=%d, clean n=%d" % (len(leaked), len(clean)))
    else:
        clean = [r for r in F if r["kind"] != "swap"]
        print("  F clean n=%d" % len(clean))
    print("  dup ids in A:", sum(1 for r in A if r["dup_id"]), "| not first_of_id in A:", sum(1 for r in A if not r["first_of_id"]))
    print("  dup ids in F:", sum(1 for r in F if r["dup_id"]), "| not first_of_id in F:", sum(1 for r in F if not r["first_of_id"]))
    print("  A by cohort x kind:", sorted(Counter((r["cohort"], r["kind"]) for r in A).items()))
    print("  A by cohort x config:", sorted(Counter((r["cohort"], r["config"]) for r in A).items()))
    print("  A by cohort x complexity:", sorted(Counter((r["cohort"], r["complexity"]) for r in A).items()))
    print("  A ctx_has_gold_call:", sorted(Counter((r["cohort"], r["ctx_has_gold_call"]) for r in A).items()))
    print("  A ctx_has_same_tool_call:", sorted(Counter((r["cohort"], r["ctx_has_same_tool_call"]) for r in A).items()))
    print("  A n_recent>0:", sorted(Counter((r["cohort"], r["n_recent"] > 0) for r in A).items()))
    for s in SYS:
        print(f"  [{s}] status:", Counter(r["sys"][s].get("status") for r in A).most_common(8),
              "| reason:", Counter(r["sys"][s].get("reason") for r in A).most_common(8),
              "| llm_error:", Counter(bool(r["sys"][s].get("llm_error")) for r in A))
    # is hit equivalent to having a tool / payload?
    for s in SYS:
        c = Counter((r["sys"][s]["hit"], r["sys"][s]["tool"] is not None, r["sys"][s]["payload"] is not None) for r in A)
        print(f"  [{s}] (hit, tool!=None, payload!=None):", sorted(c.items()))
    # off_hit vs hit mismatch for SpanCall on A
    for s in ("ub", "mb"):
        print(f"  [{s}] A rows where off_hit != hit:", sum(1 for r in A if r["sys"][s]["off_hit"] != r["sys"][s]["hit"]),
              "| off_correct != correct:", sum(1 for r in A if r["sys"][s]["off_correct"] != r["sys"][s]["correct"]))
    # correct without hit on A?
    for s in SYS:
        print(f"  [{s}] A rows correct-without-hit:", sum(1 for r in A if r["sys"][s]["correct"] and not r["sys"][s]["hit"]))
