import json, collections
E="/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/eval_v4/"
R="/Users/linhnguyen/Documents/Work/Research/spancall_all/spancall/results/v4_eval/"
for s in ["fair_hermes_eval","fair_xlam_eval"]:
    rows=[json.loads(l) for l in open(E+s+".jsonl")]
    print("=====",s,len(rows))
    r=rows[0]
    print("keys",{k:type(v).__name__ for k,v in r.items()})
    print(json.dumps({k:(v if len(json.dumps(v))<1500 else json.dumps(v)[:1500]+'...') for k,v in r.items()},indent=1)[:5000])
    print("stratum",collections.Counter(x["stratum"] for x in rows))
    print("ngold",collections.Counter((x["stratum"],len(x["ground_truth_calls"])) for x in rows))
    print("unique ids",len({x["sample_id"] for x in rows}), "unique F", len({x["sample_id"] for x in rows if x["stratum"]=="F"}))
    print("aug_type",collections.Counter((x["stratum"],x["metadata"].get("aug_type")) for x in rows))
    print("aug_chain",collections.Counter((x["stratum"],json.dumps(x["metadata"].get("aug_chain"))) for x in rows).most_common(40))
    print("config",collections.Counter((x["stratum"],x["metadata"].get("config")) for x in rows))
    print("metadata keys",collections.Counter(k for x in rows for k in x["metadata"]))
    print("ids",[x["sample_id"] for x in rows[:12]])
for b in ["spancall_v4_ultrabert_32k","spancall_v4_modernbert_8k"]:
    for s in ["fair_hermes_eval","fair_xlam_eval"]:
        rows=[json.loads(l) for l in open(R+b+"/preds_"+s+"_twostep.jsonl")]
        print("-----",b,s,len(rows),list(rows[0].keys()))
        print(json.dumps(rows[0])[:800])
        print(collections.Counter(x["hit"] for x in rows), collections.Counter(x.get("abstain_reason") for x in rows).most_common(8))
import os
for slug in sorted(os.listdir(R+"llm")):
    for s in ["fair_hermes_eval","fair_xlam_eval"]:
        rows=[json.loads(l) for l in open(R+"llm/"+slug+"/"+s+"_preds.jsonl")]
        print("#####",slug,s,len(rows),list(rows[0].keys()), "unique",len({x["sample_id"] for x in rows}))
    print(json.dumps(rows[0])[:1200])
