import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_hermes")
from common import *
import numpy as np
T=json.load(open(OUT+"scored_rows.json")); rows=jl(E+"fair_hermes_eval.jsonl"); F=[t for t in T if t["stratum"]=="F"]; L=[t for t in F if t["leaked"]]; NL=[t for t in F if not t["leaked"]]
C=[t for t in F if (not t["leaked"] or t["mine"]=="gold") and t["kind"]!="swap"]; TY=[t["pos"] for t in L if t["naive"]=="call_gold" and t["bal"]==-1]
def vals(drop,add):
    s=[t for t in C if t["pos"] not in drop]+[T[p] for p in add]; return len(s),{k:(sum(t[k+":com"] for t in s),round(100*sum(t[k+":com"] for t in s)/len(s),1)) for k in SYS}
def hit(v): n,c=v; l=[c[k][1] for k in LLM]; return n==483 and c["ub"][1]==56.7 and c["mb"][1]==41.0 and min(l)==84.1 and max(l)==90.1
print("H6 reconcile: two real requests dropped + one thank-you kept, among the 5 'another one' rows")
import itertools
for a,b in itertools.combinations([104,167,1087,1619,1727],2):
    g=[(y,rows[y]["utterance"]) for y in TY if hit(vals({a,b},[y]))]
    if g: print("  drop",a,b,"keep one of",g)
print("example drop 167+1727 keep 481:",vals({167,1727},[481]))
print("mine:",vals(set(),[])); print("sensitivity, also dropping the five 'another one' rows:",vals({104,167,1087,1619,1727},[]))
print("\nexact two-decimal values behind H2-H7")
A=[t for t in L if t["naive"]=="prose"]; B=[t for t in L if t["naive"]=="call_other"]; Cc=[t for t in L if t["naive"]=="call_gold"]
for nm,s,f in [("H3 commit",A,"hit"),("H3 right",A,"com"),("H4 right",B,"com"),("H4 orig",B,"orig"),("H5 right",Cc,"com")]: print("  ",nm,len(s),{k:(sum(bool(t[k+":"+f]) for t in s),round(100*sum(bool(t[k+":"+f]) for t in s)/len(s),2)) for k in SYS})
for nm,s in [("H7 no-call leaked",L),("H7 no-call other",NL)]: print("  ",nm,len(s),{k:(sum(not t[k+":hit"] for t in s),round(100*sum(not t[k+":hit"] for t in s)/len(s),2)) for k in LLM})
print("\nprompt_tokens ~ context chars + tools chars (OLS on the F rows): does the context enter the LLM prompt?")
for k,f in LLM.items():
    d={x["sample_id"]:x["features"]["prompt_tokens"] for x in jl(R+"llm/"+f+"/fair_hermes_eval_preds.jsonl")}
    seen=set(); X=[]; y=[]
    for t in F:
        if t["sid"] in seen: continue
        seen.add(t["sid"]); r=rows[t["pos"]]
        X.append([1,sum(len(c["key"])+len(str(c["value"]))+6 for c in r["recent_context"] or []),len(json.dumps(r["tools"])),len(r["utterance"])]); y.append(d[t["sid"]])
    X=np.array(X,float); y=np.array(y,float); b,*_=np.linalg.lstsq(X,y,rcond=None); e=y-X@b; print(f"   {k:>10} tokens per context char {b[1]:.3f}  R2 {1-e.var()/y.var():.3f}")
