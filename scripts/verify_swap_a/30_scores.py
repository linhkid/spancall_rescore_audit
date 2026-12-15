import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_swap_a")
from common import *
import collections, numpy as np
from spancall.eval.toolcall.evaluator import payload_equal, _deep_equal
from spancall.eval.llm_parity import load_samples
from spancall.eval.hybrid_fill import is_complex_tool, find_tool_schema
from spancall.lean.eval_p1 import classify_sample_complexity, classify_eval_cohort

def load(corpus):
    sp=CORP[corpus]
    S,R=load_samples(EV+sp+".jsonl")
    P={}; BYID={}
    for s in ("ub","mb"):
        pr=rd(RES+f"{SC[s]}/preds_{sp}_twostep.jsonl")
        assert [p["sample_id"] for p in pr]==[r["sample_id"] for r in R]
        P[s]=pr; BYID[s]={p["sample_id"]:p for p in pr}            # last row wins
    for s in LLM:
        pr=rd(RES+f"llm/{s}/{sp}_preds.jsonl")
        d={}
        for p in pr:
            assert p["sample_id"] not in d; d[p["sample_id"]]=p
        BYID[s]=d; P[s]=[d[r["sample_id"]] for r in R]
    return S,R,P,BYID

def exact(p,tool,args,schema,need_hit=True):
    if need_hit and not p.get("hit"): return False
    return p.get("tool_name")==tool and bool(payload_equal(args,p.get("payload"),schema))

if __name__=="__main__":
    out={}
    for c in CORP:
        S,R,P,BY=load(c); n=len(R)
        K=[kind(r) for r in R]; o=out[c]={}
        G=[gold(r) for r in R]; SCH=[find_tool_schema(s,g[0]) for s,g in zip(S,G)]
        coh=[classify_eval_cohort(r) for r in R]
        o["rows"]=n; o["strata"]=dict(collections.Counter(r["stratum"] for r in R))
        o["kind_by_stratum"]={f"{a}/{b}":v for (a,b),v in sorted(collections.Counter((r["stratum"],k) for r,k in zip(R,K)).items())}
        o["cohorts"]=dict(collections.Counter(coh))
        # ---------- 3. swap rows
        sw=[i for i in range(n) if K[i]=="swap"]
        assert all(R[i]["stratum"]=="F" for i in sw)
        o["n_swap"]=len(sw); o["swap_source_examples"]=len({cluster(R[i]["sample_id"]) for i in sw})
        o["swap_dup_ids"]=len(sw)-len({R[i]["sample_id"] for i in sw})
        o["swap_complexity"]=dict(collections.Counter(classify_sample_complexity(R[i]) for i in sw))
        SG={}
        eqv=0
        for i in sw:
            h=swap_params(R[i]["sample_id"],G[i][1]); assert len(h)==1,(R[i]["sample_id"],h)
            SG[i]=swapped(G[i][1],*h[0])
            eqv+= bool(payload_equal(G[i][1],SG[i],SCH[i]))
        o["swap_rows_where_both_golds_are_equal"]=eqv
        o["swap_scores"]={}
        for s in SYS:
            b=[exact(P[s][i],*G[i],SCH[i]) for i in sw]
            x=[exact(P[s][i],G[i][0],SG[i],SCH[i]) for i in sw]
            hit=[bool(P[s][i].get("hit")) for i in sw]
            b_off=[exact(P[s][i],*G[i],SCH[i],need_hit=False) for i in sw]
            o["swap_scores"][s]=dict(n=len(sw),committed=sum(hit),bench=sum(b),exch=sum(x),both=sum(p and q for p,q in zip(b,x)),
                neither=sum(h and not(p or q) for h,p,q in zip(hit,b,x)),bench_rate=sum(b)/len(sw),exch_rate=sum(x)/len(sw),
                official_bench=sum(b_off))
        # ---------- 4. the paper's swap counter over stratum F
        F=[i for i in range(n) if R[i]["stratum"]=="F"]
        o["nF"]=len(F); o["counter"]={}
        for s in SYS:
            cn=collections.Counter()
            for i in F:
                p=BY[s][R[i]["sample_id"]]; t,a=G[i]
                if not p.get("hit") or p.get("tool_name")!=t: continue
                pa=p.get("payload") or {}
                if set(pa)!=set(a): continue
                if payload_equal(a,p.get("payload"),SCH[i]): continue
                cn["wVal"]+=1
                gv=[str(v).lower() for v in a.values()]; pv=[str(v).lower() for v in pa.values()]
                if sorted(gv)==sorted(pv) and gv!=pv:
                    cn["swap"]+=1; cn["swap_on_swap_rows" if K[i]=="swap" else "swap_on_other_rows"]+=1
                    if K[i]=="swap":
                        cn["counted_and_equal_to_exchanged_gold"]+= bool(payload_equal(SG[i],pa,SCH[i]))
                    else: cn["other_kind_"+K[i]]+=1
            o["counter"][s]={k:cn[k] for k in ["wVal","swap","swap_on_swap_rows","swap_on_other_rows","counted_and_equal_to_exchanged_gold"]}|{k:v for k,v in cn.items() if k.startswith("other_kind")}
        # ---------- 5. stratum A
        A=[i for i in range(n) if R[i]["stratum"]=="A"]
        o["nA"]=len(A)
        o["A_gold_calls_per_row"]=dict(collections.Counter(len(R[i]["ground_truth_calls"]) for i in A))
        o["A_gold_tool_offered"]=sum(G[i][0] in {t["name"] for t in R[i]["tools"]} for i in A)
        o["A_gold_has_args"]=sum(bool(G[i][1]) for i in A)
        o["A_expected_abstain_meta"]=dict(collections.Counter(str(meta(R[i]).get("expected_abstain"))+"/"+str(meta(R[i]).get("abstain_reason")) for i in A))
        o["A_kinds"]={f"{a}/{b}":v for (a,b),v in sorted(collections.Counter((coh[i],K[i]) for i in A).items())}
        o["A"]={}
        for co in ("A_clean","A_adv","all_A"):
            idx=[i for i in A if co=="all_A" or coh[i]==co]
            o["A"][co]={"n":len(idx),"clusters":len({cluster(R[i]["sample_id"]) for i in idx})}
            for s in SYS:
                hit=np.array([bool(P[s][i].get("hit")) for i in idx]); ok=np.array([exact(P[s][i],*G[i],SCH[i]) for i in idx])
                rt=np.array([bool(P[s][i].get("hit")) and P[s][i].get("tool_name")==G[i][0] for i in idx])
                o["A"][co][s]=dict(correct=int(ok.sum()),wrong=int((hit&~ok).sum()),none=int((~hit).sum()),call=int(hit.sum()),right_tool=int(rt.sum()))
    json.dump(out,open(OUT+"3_4_5_scores.json","w"),indent=1,ensure_ascii=False)
    fun={(r["split"],r["system"]):r for r in json.load(open(RES+"paper_funnel.json"))}
    for c,o in out.items():
        print("=====",c,{k:o[k] for k in ["rows","strata","kind_by_stratum","cohorts","n_swap","swap_source_examples","swap_dup_ids","swap_complexity","swap_rows_where_both_golds_are_equal","nF","nA","A_gold_calls_per_row","A_gold_tool_offered","A_gold_has_args","A_expected_abstain_meta","A_kinds"]})
        print("-- swap rows: committed-only exact vs benchmark / exchanged gold")
        for s in SYS:
            d=o["swap_scores"][s]; print(f"   {s:42s} bench {d['bench']:3d}/{d['n']} {d['bench_rate']:.4f} (official {d['official_bench']}) | exch {d['exch']:3d} {d['exch_rate']:.4f} | committed {d['committed']} both {d['both']} neither {d['neither']}")
        print("-- counter: mine vs stored")
        for s in SYS:
            d=o["counter"][s]; nm=SC[s] if s in SC else "llm:"+s; f=fun[(CORP[c],nm)]
            print(f"   {s:42s} wVal {d['wVal']} / {f['wVal']}  swap {d['swap']} / {f['swap']}  on swap rows {d['swap_on_swap_rows']}  other {d['swap_on_other_rows']} | eq exch gold {d['counted_and_equal_to_exchanged_gold']}", {k:v for k,v in d.items() if k.startswith("other_kind")})
        print("-- stratum A")
        for co,a in o["A"].items():
            print("  ",co,a["n"],"clusters",a["clusters"])
            for s in SYS:
                d=a[s]; m=a["n"]; print(f"     {s:42s} correct {d['correct']:3d} {d['correct']/m:.4f} wrong {d['wrong']:3d} {d['wrong']/m:.4f} none {d['none']:3d} {d['none']/m:.4f} | call {d['call']/m:.4f} right tool {d['right_tool']}")
