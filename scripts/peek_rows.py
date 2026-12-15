import json, random, sys
rows=[json.loads(l) for l in open(sys.argv[1])]
ev={}
for sp in ("fair_hermes_eval","fair_xlam_eval"):
    ev[sp]=[json.loads(l) for l in open(f"{sys.argv[2]}/{sp}.jsonl")]
rng=random.Random(7)
def short(s,n=230): 
    s=str(s).replace("\n"," "); return s if len(s)<=n else s[:n]+"…"
leaked=[r for r in rows if r["corpus"]=="hermes" and r["stratum"]=="F" and r["ctx_has_gold_call"] and r["kind"]=="natural"]
print("### LEAKED HERMES ROWS (natural), sample of 4 of", len(leaked))
for r in rng.sample(leaked,4):
    raw=ev[r["split"]][r["row_idx"]]
    print("\n id:", r["sample_id"])
    for c in raw["recent_context"]:
        print("   ctx", c["key"], "=", short(c["value"],200))
    print("   UTTERANCE:", short(r["utterance"]))
    print("   GOLD:", r["gold_tool"], json.dumps(r["gold_args"]))
    print("   ub:", r["sys"]["ub"]["hit"], r["sys"]["ub"]["tool"], json.dumps(r["sys"]["ub"]["payload"]), "| gemma_nr:", r["sys"]["gemma_nr"]["hit"], r["sys"]["gemma_nr"]["tool"], json.dumps(r["sys"]["gemma_nr"]["payload"]), "| gptoss_r:", r["sys"]["gptoss_r"]["hit"], r["sys"]["gptoss_r"]["tool"], json.dumps(r["sys"]["gptoss_r"]["payload"]))
sw=[r for r in rows if r["corpus"]=="xlam" and r["stratum"]=="F" and r["kind"]=="swap"]
print("\n### xLAM SWAP ROWS, sample of 4 of", len(sw))
for r in rng.sample(sw,4):
    print("\n id:", r["sample_id"])
    print("   UTTERANCE:", short(r["utterance"],300))
    print("   GOLD (benchmark):", json.dumps(r["gold_args"]))
    print("   GOLD swapped    :", json.dumps(r["gold_args_swapped"]))
    print("   ub:", json.dumps(r["sys"]["ub"]["payload"]), "| gemma_nr:", json.dumps(r["sys"]["gemma_nr"]["payload"]), "| qwen_r:", json.dumps(r["sys"]["qwen_r"]["payload"]))
