"""Exploration (read-only): SpanCall abstain reasons, cluster structure, leaked-row structure."""
import json, re, sys
from collections import Counter, defaultdict
AUD = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit"
rows = [json.loads(l) for l in open(AUD + "/out/tier1_rows.jsonl", encoding="utf-8")]
SYS = ["ub", "mb", "gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]
def clean(r): return r["stratum"] == "F" and not r["ctx_has_gold_call"] and r["kind"] != "swap"

print("== SpanCall status / reason on clean F rows")
for s in ("ub", "mb"):
    for corpus in ("hermes", "xlam"):
        c = Counter()
        for r in rows:
            if r["corpus"] == corpus and clean(r):
                x = r["sys"][s]
                reason = re.sub(r":.*", "", x["reason"] or "") if not x["hit"] else ""
                c[(x["hit"], x["status"], reason)] += 1
        print(s, corpus, sorted(c.items(), key=lambda kv: -kv[1]))
print("== full reasons (ub, clean, top 25)")
c = Counter((r["sys"]["ub"]["reason"] or "")[:70] for r in rows if clean(r) and not r["sys"]["ub"]["hit"])
for k, v in c.most_common(25): print("   ", v, k)

print("\n== clusters (root) among F rows")
for corpus in ("hermes", "xlam"):
    F = [r for r in rows if r["corpus"] == corpus and r["stratum"] == "F"]
    C = [r for r in F if clean(r)]
    print(corpus, "F rows", len(F), "roots", len(set(r["root"] for r in F)), "| clean rows", len(C), "roots", len(set(r["root"] for r in C)),
          "| rows/root dist (clean):", sorted(Counter(Counter(r["root"] for r in C).values()).items()))
    # unique sample ids
    print("   unique sample_ids in clean:", len(set(r["sample_id"] for r in C)), "| roots shared between clean & non-clean F:",
          len(set(r["root"] for r in C) & set(r["root"] for r in F if not clean(r))))
    for cx in ("normal", "complex"):
        cc = [r for r in C if r["complexity"] == cx]
        print("   clean", cx, len(cc), "roots", len(set(r["root"] for r in cc)), "first_of_id", sum(r["first_of_id"] for r in cc))

print("\n== leaked rows: where do gold scalar args appear?")
H = [r for r in rows if r["corpus"] == "hermes" and r["stratum"] == "F"]
c = Counter()
for r in H:
    if r["ctx_has_gold_call"]:
        n = r["n_scalar_args"]; u = r["n_scalar_args_in_utt"]
        where = "no_scalar_args" if n == 0 else ("all_in_utt" if u == n else ("none_in_utt" if u == 0 else "some_in_utt"))
        c[(r["kind"] == "swap", where)] += 1
print(sorted(c.items()))
print("n_prev_user_turns:", sorted(Counter(r["n_prev_user_turns"] for r in H if r["ctx_has_gold_call"]).items()))
print("n_reply_rows:", sorted(Counter(r["n_reply_rows"] for r in H if r["ctx_has_gold_call"]).items()))
print("n_ctx_tool_calls:", sorted(Counter(r["n_ctx_tool_calls"] for r in H if r["ctx_has_gold_call"]).items()))
print("config:", Counter((r["config"], r["ctx_has_gold_call"]) for r in H))

print("\n== LLM tok_out for no-call rows (hermes F), median")
import statistics
for s in SYS[2:]:
    for sub, f in (("leaked", lambda r: r["ctx_has_gold_call"]), ("clean", clean)):
        v = [r["sys"][s]["tok_out"] for r in H if f(r) and not r["sys"][s]["hit"] and r["sys"][s]["tok_out"] is not None]
        w = [r["sys"][s]["tok_out"] for r in H if f(r) and r["sys"][s]["hit"] and r["sys"][s]["tok_out"] is not None]
        print(f"   {s:10s} {sub:6s} no-call n={len(v):4d} median_tok_out={statistics.median(v) if v else None} zero_tok={sum(1 for x in v if not x)} | call n={len(w)} median_tok_out={statistics.median(w) if w else None}")
