import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_swap_a")
from common import *
import importlib.util, collections
spec=importlib.util.spec_from_file_location("sc",AUD+"scripts/verify_swap_a/30_scores.py"); sc=importlib.util.module_from_spec(spec); spec.loader.exec_module(sc)
def sym(a,b):
    """interchangeable by name only: single letters a/b, x/y, or same stem with a trailing 1/2"""
    a,b=sorted((a.lower(),b.lower()))
    if (a,b) in {("a","b"),("x","y"),("m","n"),("p","q"),("first","second"),("s","t")}: return True
    return len(a)>1 and a[:-1]==b[:-1] and a[-1]=="1" and b[-1]=="2"
out={}
for c in CORP:
    S,R,P,BY=sc.load(c); sw=[i for i,r in enumerate(R) if kind(r)=="swap"]
    grp=collections.defaultdict(list); names=collections.Counter()
    for i in sw:
        pr=swap_params(R[i]["sample_id"],gold(R[i])[1])[0]; k="symmetric names" if sym(*pr) else "other"
        grp[k].append(i); 
        if k!="other": names[(gold(R[i])[0],)+pr]+=1
    print("==",c,{k:len(v) for k,v in grp.items()},names.most_common(12)); out[c]={}
    for k,idx in grp.items():
        for s in SYS:
            b=x=nc=0
            for i in idx:
                t,a=gold(R[i]); sch=sc.find_tool_schema(S[i],t); g2=swapped(a,*swap_params(R[i]["sample_id"],a)[0])
                b+=sc.exact(P[s][i],t,a,sch); x+=sc.exact(P[s][i],t,g2,sch); nc+=not P[s][i].get("hit")
            out[c][f"{k}|{s}"]=[b,x,nc,len(idx)]; print(f"   {k:16s}{s:42s} benchmark order {b}/{len(idx)}  order of the sentence {x}/{len(idx)}  no call {nc}")
    # same tools, rows that are not swap rows: does the gold follow the order of mention, and does SpanCall?
    tools={n[0] for n in names}
    z=collections.Counter()
    for i,r in enumerate(R):
        if r["stratum"]!="F" or kind(r)=="swap" or gold(r)[0] not in tools: continue
        t,a=gold(r); ks=[(p,q) for p in a for q in a if p<q and sym(p,q)]
        if len(ks)!=1 or a[ks[0][0]]==a[ks[0][1]]: continue
        z["rows"]+=1; sch=sc.find_tool_schema(S[i],t)
        for s in ("ub","mb"):
            z[s+" gold order"]+=sc.exact(P[s][i],t,a,sch); z[s+" reversed"]+=sc.exact(P[s][i],t,swapped(a,*ks[0]),sch)
    print("   same tools, non-swap F rows:",dict(z)); out[c]["non_swap"]=dict(z)
json.dump(out,open(OUT+"9_symmetric.json","w"),indent=1)
