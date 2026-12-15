import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_swap_a")
from common import *
import importlib.util, collections, numpy as np
spec=importlib.util.spec_from_file_location("sc",AUD+"scripts/verify_swap_a/30_scores.py"); sc=importlib.util.module_from_spec(spec); spec.loader.exec_module(sc)
from spancall.eval.toolcall.evaluator import payload_equal
out={}
# ---- S1: exact reconstruction, case-sensitive or case-insensitive first occurrence
tot=ok=noex=0
for f in ["hermes_eval","xlam_eval","hermes_test_ood_schema","xlam_test_ood_schema"]:
    rows=rd(RAW+f+".jsonl"); by=collections.defaultdict(list)
    for r in rows: by[r["sample_id"]].append(r)
    for r in rows:
        if "::swap_" not in r["sample_id"]: continue
        bs=by.get(base_id(r["sample_id"]),[])
        if not bs: continue
        tot+=1; a=gold(r)[1]; pa,pb=swap_params(r["sample_id"],a)[0]; done=False
        for b in bs:
            for fl in (0,re.I):
                m=[re.search(r"(?<!\w)"+re.escape(str(a[p]))+r"(?!\w)",b["utterance"],fl) for p in (pa,pb)]
                if not all(m): continue
                lo,hi=sorted([m[0].span(),m[1].span()]); u=b["utterance"]
                if lo[1]<=hi[0] and u[:lo[0]]+u[hi[0]:hi[1]]+u[lo[1]:hi[0]]+u[lo[0]:lo[1]]+u[hi[1]:]==r["utterance"]: done=True
        ok+=done
        noex+= not any(gold(b)==(gold(r)[0],swapped(a,pa,pb)) for b in bs)
print("S1 rows with base",tot,"utterance = base with the two values exchanged",ok,"| gold never the exchanged base gold",noex)
out["S1"]=[tot,ok,noex]
# ---- S3: all 64 stored cells, split; what the counted cases equal
fun={(r["split"],r["system"]):r for r in json.load(open(RES+"paper_funnel.json"))}
seen=bad=0; agg={}
for c in CORP:
    S,R,P,BY=sc.load(c); F=[i for i,r in enumerate(R) if r["stratum"]=="F"]; K=[kind(r) for r in R]
    G=[gold(r) for r in R]; SCH=[sc.find_tool_schema(s,g[0]) for s,g in zip(S,G)]
    def count(get):
        z=collections.Counter()
        for i in F:
            p=get(i); t,a=G[i]
            if not p or not p.get("hit") or p.get("tool_name")!=t: continue
            pa=p.get("payload") or {}
            if set(pa)!=set(a): continue
            z["comparable_"+("swap" if K[i]=="swap" else "other")]+=1
            if payload_equal(a,p.get("payload"),SCH[i]): continue
            gv=[str(v).lower() for v in a.values()]; pv=[str(v).lower() for v in pa.values()]
            if sorted(gv)==sorted(pv) and gv!=pv:
                z["n"]+=1; z["swaprow"]+=K[i]=="swap"
                if K[i]=="swap": z["eq_exchanged"]+=bool(payload_equal(swapped(a,*swap_params(R[i]["sample_id"],a)[0]),pa,SCH[i]))
        return z
    idr=[r["sample_id"] for r in R]
    for s in SYS:
        z=count(lambda i:BY[s][idr[i]]); agg[(c,s)]=z; seen+=1; bad+= z["n"]!=fun[(CORP[c],SC.get(s,"llm:"+s))]["swap"]
    for a in SC:
        for l in LLM:
            z=count(lambda i:BY[a][idr[i]] if BY[a][idr[i]].get("hit") else BY[l][idr[i]]); seen+=1; bad+= z["n"]!=fun[(CORP[c],f"router:{SC[a]}+{l}")]["swap"]
            z=count(lambda i:BY[l][idr[i]] if (not BY[a][idr[i]].get("hit") or sc.is_complex_tool(sc.find_tool_schema(S[i],BY[a][idr[i]].get("tool_name")))) else BY[a][idr[i]]); seen+=1; bad+= z["n"]!=fun[(CORP[c],f"router_schema:{SC[a]}+{l}")]["swap"]
    q={k:sum(agg[(c,s)][k] for s in LLM) for k in ("n","swaprow","eq_exchanged","comparable_swap","comparable_other")}
    print(c,"six LLMs:",q,"| outside swap rows:",{s:agg[(c,s)]["n"]-agg[(c,s)]["swaprow"] for s in SYS})
    out["S3_"+c]={"llm_totals":q,"outside":{s:agg[(c,s)]["n"]-agg[(c,s)]["swaprow"] for s in SYS}}
print("S3 stored cells compared",seen,"mismatching",bad); out["S3_cells"]=[seen,bad]
# ---- A3 robustness: cluster over stratum-A clusters, rows, or whole-file clusters; three seeds
def intervals(c,mode,seed,B=10000):
    S,R,P,BY=D[c]; rng=np.random.default_rng(seed)
    A=np.array([r["stratum"]=="A" for r in R]); W=np.zeros((len(R),8))
    for j,s in enumerate(SYS):
        for i in np.flatnonzero(A): p=P[s][i]; W[i,j]=bool(p.get("hit")) and not sc.exact(p,*gold(R[i]),sc.find_tool_schema(S[i],gold(R[i])[0]))
    keep=np.ones(len(R),bool) if mode=="file_clusters" else A
    cl=np.array([r["sample_id"]+"#"+str(i) if mode=="rows" else cluster(r["sample_id"]) for i,r in enumerate(R)])[keep]
    V=np.stack([W[:,a]-W[:,l] for a in (0,1) for l in range(2,8)],1)[keep]; n=A[keep].astype(float)
    u,inv=np.unique(cl,return_inverse=True); k=len(u); sm=np.zeros((k,12)); np.add.at(sm,inv,V); nn=np.bincount(inv,weights=n,minlength=k)
    est=np.zeros((B,12))
    for b in range(B):
        w=np.bincount(rng.integers(0,k,k),minlength=k); est[b]=w@sm/(w@nn)
    return V.sum(0)/n.sum()*100, np.percentile(est,2.5,0)*100, np.percentile(est,97.5,0)*100
D={c:sc.load(c) for c in CORP}
for c in CORP:
    for mode in ("stratumA_clusters","rows","file_clusters"):
        for seed in (1,2,3):
            pt,lo,hi=intervals(c,mode,seed)
            if seed==1: print(c,mode,"ub",[f"{a:+.1f}[{b:+.1f},{d:+.1f}]" for a,b,d in zip(pt[:6],lo[:6],hi[:6])],"mb",[f"{a:+.1f}[{b:+.1f},{d:+.1f}]" for a,b,d in zip(pt[6:],lo[6:],hi[6:])])
            out[f"A3_{c}_{mode}_{seed}"]={"below0_ub":int((hi[:6]<0).sum()),"below0_mb":int((hi[6:]<0).sum()),"above0_ub":int((lo[:6]>0).sum()),"above0_mb":int((lo[6:]>0).sum())}
        print("   counts over 3 seeds",[out[f"A3_{c}_{mode}_{s}"] for s in (1,2,3)])
# ---- A2: wrong calls with the right tool; A4: does the character break a gold value?
for c in CORP:
    S,R,P,BY=D[c]; A=[i for i,r in enumerate(R) if r["stratum"]=="A"]
    w={s:[sum(bool(P[s][i].get("hit")) and not sc.exact(P[s][i],*gold(R[i]),sc.find_tool_schema(S[i],gold(R[i])[0])) and P[s][i]["tool_name"]==gold(R[i])[0] for i in A), sum(bool(P[s][i].get("hit")) and not sc.exact(P[s][i],*gold(R[i]),sc.find_tool_schema(S[i],gold(R[i])[0])) for i in A)] for s in SYS}
    print(c,"A2 wrong calls that name the gold tool / all wrong calls",w); out["A2_right_tool_"+c]=w
    adv=[i for i in A if sc.classify_eval_cohort(R[i])=="A_adv"]; br=0
    for i in adv:
        t="\n".join([R[i]["utterance"]]+[str(v.get("value")) for v in R[i]["recent_context"] or []]); cl=t.replace("​","").replace("�","")
        br+=any(str(v) in cl and str(v) not in t for v in gold(R[i])[1].values() if not isinstance(v,(dict,list)))
    print(c,"A4 rows where the character sits inside the only occurrence of a gold value:",br,"of",len(adv)); out["A4_break_"+c]=[br,len(adv)]
json.dump(out,open(OUT+"8_attacks2.json","w"),indent=1)
