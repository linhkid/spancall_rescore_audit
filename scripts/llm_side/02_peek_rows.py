"""Look at raw eval rows (data only; nothing from the data is executed)."""
import json, sys
P = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/eval_v4/fair_hermes_eval.jsonl"
T = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/out/tier1_rows.jsonl"
raw = [json.loads(l) for l in open(P, encoding="utf-8")]
rows = [json.loads(l) for l in open(T, encoding="utf-8") if '"corpus": "hermes"' in l]
assert len(raw) == len(rows)
def clip(s, n=700):
    s = str(s)
    return s if len(s) <= n else s[:n] + f"...[+{len(s)-n} chars]"
shown = 0
want = sys.argv[1] if len(sys.argv) > 1 else "leaked"
start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
nshow = int(sys.argv[3]) if len(sys.argv) > 3 else 3
for i, (a, r) in enumerate(zip(raw, rows)):
    assert a["sample_id"] == r["sample_id"]
    if i < start or r["stratum"] != "F":
        continue
    if want == "leaked" and not r["ctx_has_gold_call"]:
        continue
    if want == "clean" and (r["ctx_has_gold_call"] or r["kind"] == "swap"):
        continue
    print("=" * 100)
    print("row", i, "id", a["sample_id"], "| kind", r["kind"], "| config", r["config"], "| complexity", r["complexity"])
    print("keys:", list(a.keys()))
    print("UTTERANCE:", clip(a["utterance"]))
    print("GOLD:", json.dumps(a["ground_truth_calls"], ensure_ascii=False)[:600])
    print("RECENT_CONTEXT (%d rows):" % len(a.get("recent_context") or []))
    for c in a.get("recent_context") or []:
        print("   -", c.get("key"), "=", clip(c.get("value"), 500))
    print("TOOLS:", [t.get("name") for t in a["tools"]])
    print("TOOL[0]:", clip(json.dumps(a["tools"][0], ensure_ascii=False), 900))
    print("metadata:", clip(json.dumps(a.get("metadata"), ensure_ascii=False), 500))
    for s in ("ub", "gemma_nr", "gptoss_r", "qwen_r"):
        x = r["sys"][s]
        print(f"   [{s}] hit={x['hit']} tool={x['tool']} ok={x['ok']} status={x['status']} reason={x['reason']} payload={clip(json.dumps(x['payload'], ensure_ascii=False), 300)}")
    shown += 1
    if shown >= nshow:
        break
