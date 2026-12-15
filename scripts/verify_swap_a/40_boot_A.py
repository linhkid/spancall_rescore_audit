import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_swap_a")
from common import *
import importlib.util, numpy as np
spec=importlib.util.spec_from_file_location("sc",AUD+"scripts/verify_swap_a/30_scores.py"); sc=importlib.util.module_from_spec(spec); spec.loader.exec_module(sc)
B=10000
data={}
for c in CORP:
    S,R,P,BY=sc.load(c)
    A=[i for i,r in enumerate(R) if r["stratum"]=="A"]
    coh=np.array([sc.classify_eval_cohort(R[i]) for i in A]); cl=np.array([cluster(R[i]["sample_id"]) for i in A])
    W={};C={};H={}
    for s in SYS:
        hit=np.array([bool(P[s][i].get("hit")) for i in A])
        ok=np.array([sc.exact(P[s][i],*gold(R[i]),sc.find_tool_schema(S[i],gold(R[i])[0])) for i in A])
        W[s]=(hit&~ok).astype(float); C[s]=ok.astype(float); H[s]=(~hit).astype(float)
    data[c]=dict(coh=coh,cl=cl,wrong=W,correct=C,none=H)
def boot(v,cl,rng):
    """v: rows x m matrix; resample source examples; ratio of resampled sums"""
    u,inv=np.unique(cl,return_inverse=True); k=len(u)
    sm=np.zeros((k,v.shape[1])); np.add.at(sm,inv,v); n=np.bincount(inv,minlength=k).astype(float)
    idx=rng.integers(0,k,size=(B,k)); w=np.zeros((B,k))
    for b in range(B): w[b]=np.bincount(idx[b],minlength=k)
    return (w@sm)/(w@n)[:,None]
out={}
for metric in ("wrong","correct","none"):
  for co in ("A_clean","A_adv","all_A"):
    pairs=[(a,l) for a in ("ub","mb") for l in LLM]
    for seed in (0,20261215):
        rng=np.random.default_rng(seed); pt={}; bs={}
        for c,d in data.items():
            m=np.ones(len(d["coh"]),bool) if co=="all_A" else d["coh"]==co
            V=np.stack([d[metric][a][m]-d[metric][l][m] for a,l in pairs],1)
            pt[c]=V.mean(0); bs[c]=boot(V,d["cl"][m],rng)
        pt["macro"]=(pt["hermes"]+pt["xlam"])/2; bs["macro"]=(bs["hermes"]+bs["xlam"])/2
        for scope in ("hermes","xlam","macro"):
            lo,hi=np.percentile(bs[scope],[2.5,97.5],axis=0)
            for j,(a,l) in enumerate(pairs):
                out[f"{metric}|{co}|{scope}|{a}|{l}|seed{seed}"]=[float(pt[scope][j]),float(lo[j]),float(hi[j])]
json.dump(out,open(OUT+"5_boot_A.json","w"),indent=1)
def st(x): return f"{x[0]*100:+6.1f} [{x[1]*100:+.1f},{x[2]*100:+.1f}]"+("*" if x[1]>0 or x[2]<0 else " ")
for metric in ("wrong","correct"):
  for co in ("A_clean","A_adv","all_A"):
    print(f"== {metric}-call rate, {co}, SpanCall minus LLM, points [95% CI], * = excludes 0")
    for a in ("ub","mb"):
        for l in LLM:
            print(f"  {a} - {l:42s}", "  ".join(scope[:2]+" "+st(out[f'{metric}|{co}|{scope}|{a}|{l}|seed0']) for scope in ("hermes","xlam","macro")))
mx=max(abs(out[k][i]-out[k.replace("seed0","seed20261215")][i]) for k in out if k.endswith("seed0") for i in (1,2))
print("largest interval-end difference between the two seeds (points):",mx*100)
print("== macro shares")
for co in ("A_clean","A_adv","all_A"):
    for s in SYS:
        v={m:[float(d[m][s][np.ones(len(d['coh']),bool) if co=='all_A' else d['coh']==co].mean()) for d in data.values()] for m in("correct","wrong","none")}
        print(f"  {co:8s}{s:42s}", "  ".join(f"{m} {np.mean(v[m]):.4f}" for m in v))
