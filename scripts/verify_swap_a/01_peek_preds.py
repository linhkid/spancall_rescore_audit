import json, collections
P="/Users/linhnguyen/Documents/Work/Research/spancall_all/spancall/results/v4_eval/"
E="/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/eval_v4/"
def rd(p): return [json.loads(l) for l in open(p)]
def short(o,n=1500):
    s=json.dumps(o,ensure_ascii=False); return s[:n]+("..." if len(s)>n else "")
for sp in ["fair_hermes_eval","fair_xlam_eval"]:
    ev=rd(E+sp+".jsonl")
    for m in ["spancall_v4_ultrabert_32k","spancall_v4_modernbert_8k"]:
        pr=rd(P+f"{m}/preds_{sp}_twostep.jsonl")
        print(sp,m,len(pr),"order same:",all(a["sample_id"]==b["sample_id"] for a,b in zip(ev,pr)), "keys",sorted(pr[0].keys()))
        print("  hit", collections.Counter((p.get("hit"), p.get("payload") is not None, p.get("tool_name") is not None) for p in pr))
    print(short(pr[700]))
    for slug in ["google-gemma-4-26b-a4b-it-noreasoning","openai-gpt-oss-120b-reasoning","qwen4-35b-a3b-reasoning"]:
        pr=rd(P+f"llm/{slug}/{sp}_preds.jsonl")
        print(sp,slug,len(pr),"unique",len({p["sample_id"] for p in pr}),"keys",sorted(pr[0].keys()))
        print("  missing ids:",len({e["sample_id"] for e in ev}-{p["sample_id"] for p in pr}))
        print("  hit", collections.Counter((p.get("hit"), p.get("payload") is not None, p.get("tool_name") is not None, p.get("abstain_reason")) for p in pr).most_common(12))
    print(short(pr[700]))
pf=json.load(open(P+"paper_funnel.json"))
print(type(pf), list(pf.keys())[:20] if isinstance(pf,dict) else len(pf))
print(short(pf,3500))
