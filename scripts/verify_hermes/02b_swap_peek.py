import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_hermes")
from common import *
rows=jl(E+"fair_hermes_eval.jsonl"); recs=json.load(open(OUT+"rows_fair_hermes_eval.json"))
def swap_pair(sid,gold):
    s=sid.split("::swap_")[-1]; ks=list(gold)
    c=[(a,b) for a in ks for b in ks if a!=b and s==f"{a}_{b}"]
    return c
c=collections.Counter(); shown=0
for r,x in zip(rows,recs):
    if x["kind"]!="swap" or x["stratum"]!="F": continue
    g=r["ground_truth_calls"][0]["arguments"]; p=swap_pair(x["sid"],g); c[("npairs",len(p),"leaked",x["leaked"])]+=1
    if p:
        a,b=p[0]; c[("values_equal",g[a]==g[b],"leaked",x["leaked"])]+=1
        u=r["utterance"]; ia,ib=u.find(str(g[a])),u.find(str(g[b])); c[("order a<b in utterance",ia<ib,"leaked",x["leaked"])]+=1
        if x["leaked"] and shown<4:
            shown+=1; print(x["pos"],x["sid"],"\n  U:",u,"\n  gold:",g); 
            for q in r["recent_context"]: print("   ",q["key"],"|",q["value"][:260].replace("\n"," "))
for k,v in sorted(c.items(),key=str): print(v,k)
