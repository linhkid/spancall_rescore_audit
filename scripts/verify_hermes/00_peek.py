import json, collections
E="/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/eval_v4/"
R="/Users/linhnguyen/Documents/Work/Research/spancall_all/spancall/results/v4_eval/"
rows=[json.loads(l) for l in open(E+"fair_hermes_eval.jsonl")]
print("rows",len(rows)); print("keys",collections.Counter(tuple(sorted(r)) for r in rows))
print("strata",collections.Counter(r.get("stratum") for r in rows))
r=rows[0]
def show(o,n=1500): print(json.dumps(o,ensure_ascii=False,indent=1)[:n])
print("--- row0 (no tools)"); show({k:v for k,v in r.items() if k!="tools"},4000)
print("--- tools0"); show(r["tools"][:1],1500)
print("ctx key patterns")
import re
c=collections.Counter()
for r in rows:
    for x in (r["recent_context"] or []):
        c[re.sub(r"\d+","N",x["key"])]+=1
print(c.most_common(40))
print("ctx row fields",collections.Counter(tuple(sorted(x)) for r in rows for x in (r["recent_context"] or [])))
print("gold count",collections.Counter((r["stratum"],len(r["ground_truth_calls"] or [])) for r in rows))
print("gold fields",collections.Counter(tuple(sorted(g)) for r in rows for g in (r["ground_truth_calls"] or [])))
print("meta keys",collections.Counter(k for r in rows for k in r["metadata"]).most_common())
for f in ["spancall_v4_ultrabert_32k","spancall_v4_modernbert_8k"]:
    p=[json.loads(l) for l in open(R+f+"/preds_fair_hermes_eval_twostep.jsonl")]
    print(f,len(p),sum(a["sample_id"]==b["sample_id"] for a,b in zip(p,rows))); show(p[0],1500)
import os
for s in sorted(os.listdir(R+"llm")):
    p=[json.loads(l) for l in open(R+"llm/"+s+"/fair_hermes_eval_preds.jsonl")]
    print(s,len(p),len({x["sample_id"] for x in p}),collections.Counter(tuple(sorted(x)) for x in p))
show(p[0],2500)
