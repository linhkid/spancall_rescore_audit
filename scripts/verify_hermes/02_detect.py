import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_hermes")
from common import *
def analyse(split, path):
    S,rows=load_samples(path); recs=[]
    for pos,(s,r) in enumerate(zip(S,rows)):
        g=r["ground_truth_calls"][0]; sch=gold_tool(s,g["tool_name"])
        ctx=r["recent_context"] or []
        rep=[(idx(x["key"]),d,str(x["value"])) for d,x in enumerate(ctx) if str(x["key"]).startswith("reply_")]
        turns=sorted((idx(x["key"]),str(x["value"])) for x in ctx if str(x["key"]).startswith("turn_"))
        calls=[]  # (reply_index, display_position, name, args)
        for i,d,v in rep:
            for n,a in calls_in(v): calls.append((i,d,n,a))
        strict=[c for c in calls if c[2]==g["tool_name"] and c[3]==g["arguments"]]
        loose=[c for c in calls if c[2]==g["tool_name"] and isinstance(c[3],dict) and payload_equal(g["arguments"],c[3],sch)]
        byidx=sorted(calls,key=lambda c:c[0]); bydisp=sorted(calls,key=lambda c:c[1])
        hi=max(rep,key=lambda t:t[0]) if rep else None
        hicalls=calls_in(hi[2]) if hi else []
        recs.append(dict(pos=pos,sid=r["sample_id"],stratum=r["stratum"],kind=row_kind(r),config=r["metadata"]["config"],
            n_ctx=len(ctx),n_turn=len(turns),n_reply=len(rep),n_calls=len(calls),n_prose=sum(not calls_in(v) for _,_,v in rep),
            leaked=bool(strict),leaked_loose=bool(loose),
            first_by_index=bool(strict) and byidx[0][2]==g["tool_name"] and byidx[0][3]==g["arguments"],
            first_by_display=bool(strict) and bydisp[0][2]==g["tool_name"] and bydisp[0][3]==g["arguments"],
            gold_reply_idx=min(c[0] for c in strict) if strict else None,
            first_reply_is_call=bool(byidx) and byidx[0][0]==0,
            hi_idx=hi[0] if hi else None, hi_has_call=bool(hicalls),
            hi_is_gold=bool(hicalls) and any(n==g["tool_name"] and a==g["arguments"] for n,a in hicalls),
            hi_call=hicalls[0] if hicalls else None, n_turns_meta=r["metadata"].get("turns"),gold=g,
            distinct_calls=len({json.dumps([c[2],c[3]],sort_keys=True) for c in calls})))
    json.dump(recs,open(OUT+f"rows_{split}.json","w"))
    return recs
def rep(split,recs):
    F=[x for x in recs if x["stratum"]=="F"]; L=[x for x in F if x["leaked"]]; A=[x for x in recs if x["stratum"]=="A"]
    print(f"\n== {split}: rows {len(recs)} F {len(F)} A {len(A)}")
    print("F leaked strict",len(L),f"{len(L)/len(F):.4f}","loose(payload_equal)",sum(x['leaked_loose'] for x in F))
    print("F rows with any call in context",sum(x["n_calls"]>0 for x in F),"| with context",sum(x["n_ctx"]>0 for x in F))
    print("leaked by kind",collections.Counter(x["kind"] for x in L),"of",collections.Counter(x["kind"] for x in F))
    print("leaked by config",collections.Counter(x["config"] for x in L))
    print("unique source examples among leaked",len({source(x["sid"]) for x in L}),"unique ids",len({x["sid"] for x in L}))
    print("gold is first call by reply index",sum(x["first_by_index"] for x in L),"/",len(L)," by display order",sum(x["first_by_display"] for x in L),"/",len(L))
    print("  first-by-display failures by kind",collections.Counter(x["kind"] for x in L if not x["first_by_display"]))
    print("calls in context",sorted(collections.Counter(x["n_calls"] for x in L).items()))
    print("only call in ctx",sum(x["n_calls"]==1 for x in L),"distinct calls==1",sum(x["distinct_calls"]==1 for x in L))
    nl=[x for x in F if not x["leaked"]]
    print("non-leaked F",len(nl),"with a call in ctx",sum(x["n_calls"]>0 for x in nl),collections.Counter(x["kind"] for x in nl if x["n_calls"]>0),"with ctx no call",sum(x["n_ctx"]>0 and x["n_calls"]==0 for x in nl))
    print("A leaked",sum(x["leaked"] for x in A),"/",len(A),collections.Counter(x["kind"] for x in A if x["leaked"]))
for sp in ["fair_hermes_eval","fair_xlam_eval","full_hermes_eval","full_hermes_test_ood_schema","full_hermes_test_ood_para","full_xlam_eval","full_xlam_test_ood_schema","full_xlam_test_ood_para"]:
    rep(sp,analyse(sp,E+sp+".jsonl"))
