import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_hermes")
from common import *
SP="fair_hermes_eval"
S,rows=load_samples(E+SP+".jsonl"); recs=json.load(open(OUT+f"rows_{SP}.json")); st={x["pos"]:x for x in json.load(open(OUT+"structure_naive.json"))}
def swapped(sid,gold):
    tail=sid.split("::swap_")[-1]; c=[(a,b) for a in gold for b in gold if a!=b and tail==f"{a}_{b}"]
    if len(c)!=1: return None
    a,b=c[0]; g=dict(gold); g[a],g[b]=gold[b],gold[a]; return g
P={}
for k,f in ENC.items(): P[k]=jl(R+f+f"/preds_{SP}_twostep.jsonl")
for k,f in LLM.items():
    d={x["sample_id"]:x for x in jl(R+"llm/"+f+f"/{SP}_preds.jsonl")}; P[k]=[d[r["sample_id"]] for r in rows]
T=[]
for i,(s,r,x) in enumerate(zip(S,rows,recs)):
    g=r["ground_truth_calls"][0]; sch=gold_tool(s,g["tool_name"]); t=dict(pos=i,sid=r["sample_id"],src=source(r["sample_id"]),stratum=r["stratum"],kind=x["kind"],leaked=x["leaked"],cplx=classify_sample_complexity(r))
    z=st.get(i); t["naive"]=z["cls"] if z else None; t["bal"]=z["bal"] if z else None
    if r["stratum"]=="F":
        if not x["leaked"]:
            assert x["n_ctx"]==0 and x["n_turns_meta"]==1, (i,x["n_turns_meta"]); t["mine"]="single_turn"
        else:
            assert x["n_turns_meta"]==x["n_turn"]+1
            t["mine"]="no_call" if (z["cls"]=="prose" or z["bal"]==-1) else ("gold" if z["cls"]=="call_gold" else "other_call")
    sg=swapped(r["sample_id"],g["arguments"]) if t["kind"]=="swap" else None
    assert t["kind"]!="swap" or sg is not None
    hc=z["hi_call"] if z and z["hi_call"] else None
    for k in SYS:
        p=P[k][i]; hit=bool(p["hit"]); tn=p["tool_name"]; pl=p["payload"]
        off=bool(tn==g["tool_name"] and payload_equal(g["arguments"],pl,sch))
        t[k+":hit"]=hit; t[k+":off"]=off; t[k+":com"]=off and hit
        t[k+":swp"]=bool(hit and sg is not None and tn==g["tool_name"] and payload_equal(sg,pl,sch))
        t[k+":orig"]=bool(hit and hc and tn==hc[0] and payload_equal(hc[1],pl,gold_tool(s,hc[0]))) if hc else None
        t[k+":tool"]=bool(hit and tn==g["tool_name"])
    T.append(t)
json.dump(T,open(OUT+"scored_rows.json","w"))
F=[t for t in T if t["stratum"]=="F"]
def pct(n,d): return f"{100*n/d:5.1f}" if d else "  -  "
def table(title,sel,fields=("hit","com","off")):
    n=len(sel); print(f"\n## {title}  n={n}")
    print("   "+"".join(k.rjust(12) for k in SYS))
    for f in fields:
        v=[sum(bool(t[k+":"+f]) for t in sel) for k in SYS]; print(f"{f:>4}"+"".join(f"{a:5d}/{pct(a,n)}" for a in v))
L=[t for t in F if t["leaked"]]; NL=[t for t in F if not t["leaked"]]
table("ALL F",F); table("LEAKED F",L); table("NON-LEAKED F",NL)
print("\n===== naive structural classes (rule as given)")
table("naive prose",[t for t in L if t["naive"]=="prose"])
table("naive call_gold",[t for t in L if t["naive"]=="call_gold"],("hit","com","off","orig"))
table("naive call_other",[t for t in L if t["naive"]=="call_other"],("hit","com","off","orig"))
print("\n===== corrected classes")
table("mine no_call (prose + conversations ended on user turn)",[t for t in L if t["mine"]=="no_call"])
table("  of which ended-on-user-turn rows (bal -1)",[t for t in L if t["bal"]==-1])
table("mine other_call",[t for t in L if t["mine"]=="other_call"],("hit","com","off","orig"))
table("mine gold incl swap",[t for t in L if t["mine"]=="gold"])
table("mine gold excl swap",[t for t in L if t["mine"]=="gold" and t["kind"]!="swap"])
table("leaked swap rows (gold is un-swapped, utterance is swapped)",[t for t in L if t["kind"]=="swap"],("hit","com","off","swp"))
table("non-leaked swap rows",[t for t in NL if t["kind"]=="swap"],("hit","com","off","swp"))
print("\n===== LLM no-call rate")
for nm,sel in [("leaked",L),("non-leaked",NL),("leaked excl swap",[t for t in L if t["kind"]!="swap"]),("non-leaked excl swap",[t for t in NL if t["kind"]!="swap"]),("mine no_call",[t for t in L if t["mine"]=="no_call"]),("leaked, last turn needs a call",[t for t in L if t["mine"]!="no_call"])]:
    v=[sum(not t[k+":hit"] for t in sel) for k in SYS]; print(f"{nm:>32} n={len(sel)} "+"".join(f"{k}:{a}({pct(a,len(sel)).strip()}) " for k,a in zip(SYS,v)),"| LLM mean",f"{100*sum(v[2:])/6/len(sel):.1f}")
    u={t["sid"]:t for t in sel}.values(); 
print("unique-id basis leaked/non-leaked:",len({t["sid"] for t in L}),len({t["sid"] for t in NL}))
