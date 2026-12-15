"""Exploration (read-only): stratum A structure, LLM pred file fields, dotted payload examples, API errors."""
import json, sys
from collections import Counter
AUD = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit"
REPO = "/Users/linhnguyen/Documents/Work/Research/spancall_all/spancall"
rows = [json.loads(l) for l in open(AUD + "/out/tier1_rows.jsonl", encoding="utf-8")]
LLM = ["gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]
def clip(s, n=400):
    s = str(s); return s if len(s) <= n else s[:n] + f"...[+{len(s)-n}]"

print("== stratum A: cohort x kind x has gold tool x has gold args")
print(Counter((r["corpus"], r["cohort"], r["kind"], r["gold_tool"] is not None, bool(r["gold_args"])) for r in rows if r["stratum"] == "A"))
print("== stratum F: has gold tool/args")
print(Counter((r["corpus"], r["gold_tool"] is not None, bool(r["gold_args"])) for r in rows if r["stratum"] == "F"))

print("\n== LLM raw pred file fields")
p = REPO + "/results/v4_eval/llm/google-gemma-4-26b-a4b-it-noreasoning/fair_hermes_eval_preds.jsonl"
with open(p, encoding="utf-8") as fh:
    first = json.loads(fh.readline())
print(list(first.keys()))
print(clip(json.dumps(first, ensure_ascii=False), 900))

print("\n== LLM status/reason/llm_error counts (all Tier 1 rows)")
for s in LLM:
    c = Counter()
    for r in rows:
        x = r["sys"][s]
        c[(r["corpus"], r["stratum"], x["hit"], x["status"], (x["reason"] or "")[:40], (x["llm_error"] or "")[:40])] += 1
    print(s)
    for k, v in sorted(c.items(), key=lambda kv: str(kv[0])):
        print("   ", k, v)

print("\n== dotted counts")
for s in LLM:
    c = Counter()
    for r in rows:
        x = r["sys"][s]
        if x.get("dotted"):
            c[(r["corpus"], r["stratum"], "ok=%s" % x["ok"], "ok_unflat=%s" % x["ok_unflat"])] += 1
    print(s, dict(c))

print("\n== dotted examples")
n = 0
for r in rows:
    x = r["sys"]["gemma_nr"]
    if x.get("dotted") and r["stratum"] == "F":
        print("-", r["corpus"], r["sample_id"], "| kind", r["kind"], "| ok", x["ok"], "| ok_unflat", x["ok_unflat"])
        print("    gold:", clip(json.dumps(r["gold_args"], ensure_ascii=False)))
        print("    pred:", clip(json.dumps(x["payload"], ensure_ascii=False)))
        n += 1
        if n >= 6: break
