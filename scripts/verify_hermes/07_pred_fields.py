import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_hermes")
from common import *
rows=jl(E+"fair_hermes_eval.jsonl"); ids=[r["sample_id"] for r in rows]
for k,f in ENC.items():
    p=jl(R+f+"/preds_fair_hermes_eval_twostep.jsonl"); assert [x["sample_id"] for x in p]==ids
    print(k,collections.Counter((x["hit"],x["status"],x["abstain_reason"],"payload" if x["payload"] is not None else "nopayload",len(x["calls"])) for x in p).most_common(12))
for k,f in LLM.items():
    p=jl(R+"llm/"+f+"/fair_hermes_eval_preds.jsonl"); d={x["sample_id"]:x for x in p}; assert set(d)==set(ids)
    print(k,collections.Counter((x["hit"],x["status"],x["abstain_reason"],"payload" if x["payload"] is not None else "nopayload","ncalls>1" if len(x["calls"])>1 else len(x["calls"]),"ERR" if x["features"].get("llm_error") else "") for x in p).most_common(12))
    for x in p:
        if x["features"].get("llm_error"): print("   err:",str(x["features"]["llm_error"])[:160]); break
x=next(x for x in jl(R+"llm/"+LLM["gptoss-r"]+"/fair_hermes_eval_preds.jsonl") if x["hit"]); print(json.dumps(x)[:900])
