import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_hermes")
from common import *
import numpy as np
T=json.load(open(OUT+"scored_rows.json")); F=[t for t in T if t["stratum"]=="F"]; L=[t for t in F if t["leaked"]]; NL=[t for t in F if not t["leaked"]]
res={}
def boot(sel,col,n=10000,seed=20261215):
    src=sorted({t["src"] for t in sel}); ix={s:i for i,s in enumerate(src)}; c=np.array([ix[t["src"]] for t in sel]); K=len(src)
    M=np.zeros((K,len(SYS))); N=np.zeros(K)
    for j,k in enumerate(SYS): np.add.at(M[:,j],c,np.array([float(col(t,k)) for t in sel]))
    np.add.at(N,c,1.0); rng=np.random.default_rng(seed); out=np.empty((n,len(SYS)))
    for b in range(0,n,500):
        w=rng.multinomial(K,np.full(K,1/K),size=min(500,n-b)).astype(float); out[b:b+w.shape[0]]=(w@M)/(w@N)[:,None]
    return out,K
def report(name,sel,col):
    n=len(sel); cnt=[sum(bool(col(t,k)) for t in sel) for k in SYS]; B,K=boot(sel,col); lo,hi=np.percentile(B,[2.5,97.5],axis=0)
    print(f"\n## {name}  n={n} sources={K}"); res[name]={"n":n,"sources":K}
    for j,k in enumerate(SYS):
        print(f"   {k:>10} {cnt[j]:4d}/{n} = {100*cnt[j]/n:5.1f}  [{100*lo[j]:.1f}, {100*hi[j]:.1f}]",end=""); res[name][k]=[cnt[j],round(100*cnt[j]/n,2),round(100*lo[j],2),round(100*hi[j],2)]
        if j>=2:
            for e in (0,1):
                d=B[:,e]-B[:,j]; a,b=np.percentile(d,[2.5,97.5]); print(f"  | {SYS[e]}-{k} {100*(cnt[e]-cnt[j])/n:+.1f} [{100*a:+.1f},{100*b:+.1f}]",end=""); res[name][f"{SYS[e]}-{k}"]=[round(100*(cnt[e]-cnt[j])/n,2),round(100*a,2),round(100*b,2)]
        print()
com=lambda t,k:t[k+":com"]; off=lambda t,k:t[k+":off"]; sw=lambda t,k:(t[k+":swp"] if t["kind"]=="swap" else t[k+":com"])
A=[t for t in F if not t["leaked"] or t["naive"]=="call_gold"]; Bs=[t for t in F if not t["leaked"] or t["mine"]=="gold"]; C=[t for t in Bs if t["kind"]!="swap"]
report("A naive gold-valid = non-leaked + naive call_gold (committed)",A,com)
report("B corrected gold-valid incl swap rows as labelled (committed)",Bs,com)
report("C corrected gold-valid excl swap (committed)",C,com)
report("C corrected gold-valid excl swap (official)",C,off)
report("D corrected gold-valid, swap rows scored against swapped gold (committed)",Bs,sw)
report("clean F only = non-leaked, non-swap (committed)",[t for t in NL if t["kind"]!="swap"],com)
report("leaked rows whose gold is valid, excl swap (committed)",[t for t in L if t["mine"]=="gold" and t["kind"]!="swap"],com)
json.dump(res,open(OUT+"valid_rows_results.json","w"),indent=1)
# ------------------------------------------------ attack material
S,rows=load_samples(E+"fair_hermes_eval.jsonl"); recs=json.load(open(OUT+"rows_fair_hermes_eval.json"))
P={k:jl(R+f+"/preds_fair_hermes_eval_twostep.jsonl") for k,f in ENC.items()}
for k,f in LLM.items():
    d={x["sample_id"]:x for x in jl(R+"llm/"+f+"/fair_hermes_eval_preds.jsonl")}; P[k]=[d[r["sample_id"]] for r in rows]
print("\n===== trivial copy baselines on the 944 leaked rows")
ci=cd=li=0; trivial={}
for t in L:
    r=rows[t["pos"]]; g=r["ground_truth_calls"][0]; c=[(idx(q["key"]),d,)+calls_in(q["value"])[0] for d,q in enumerate(r["recent_context"]) if q["key"].startswith("reply_") and calls_in(q["value"])]
    eq=lambda z:z[2]==g["tool_name"] and z[3]==g["arguments"]
    t["_calls"]=sorted(c,key=lambda z:z[0]); ci+=eq(min(c,key=lambda z:z[0])); cd+=eq(min(c,key=lambda z:z[1])); li+=eq(max(c,key=lambda z:z[0]))
print("copy lowest-index call",ci,"copy first displayed call",cd,"copy highest-index call",li,"of",len(L))
print("\n===== when a system commits on a leaked row, WHICH context call does it emit? (rows with >=2 distinct calls)")
def which(t,k):
    i=t["pos"]; p=P[k][i]; s=S[i]
    if not p["hit"]: return "none"
    cs=t["_calls"]; m=[z for z in cs if z[2]==p["tool_name"] and payload_equal(z[3],p["payload"],gold_tool(s,z[2]))]
    if not m: return "other"
    return "first" if m[0][0]==cs[0][0] else ("last" if m[-1][0]==cs[-1][0] else "middle")
for nm,sel in [("no_call (thanks etc.)",[t for t in L if t["mine"]=="no_call"]),("other_call",[t for t in L if t["mine"]=="other_call"])]:
    sel=[t for t in sel if len({json.dumps([z[2],z[3]],sort_keys=True) for z in t["_calls"]})>=2]; print(nm,"n",len(sel))
    for k in SYS: c=collections.Counter(which(t,k) for t in sel); print("   ",k.rjust(10),dict(c.most_common()))
print("\n===== complexity split of leaked/non-leaked"); print(collections.Counter((t["mine"],t["cplx"]) for t in F))
