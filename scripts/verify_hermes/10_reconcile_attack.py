import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_hermes")
from common import *
import itertools
T=json.load(open(OUT+"scored_rows.json")); rows=jl(E+"fair_hermes_eval.jsonl"); F=[t for t in T if t["stratum"]=="F"]; L=[t for t in F if t["leaked"]]; NL=[t for t in F if not t["leaked"]]
C=[t for t in F if (not t["leaked"] or t["mine"]=="gold") and t["kind"]!="swap"]; V=[t for t in C if t["leaked"]]; TY=[t for t in L if t["naive"]=="call_gold" and t["bal"]==-1]
base={k:sum(t[k+":com"] for t in C) for k in SYS}; print("my set",len(C),"=",len(C)-len(V),"+",len(V),base,"| thank-you rows in class c",len(TY))
def ok(c):  # what the claim prints with n=483
    r=lambda k:round(100*c[k]/483,1); l=[r(k) for k in LLM]; return r("ub")==56.7 and r("mb")==41.0 and min(l)==84.1 and max(l)==90.1
one=[v["pos"] for v in V if ok({k:base[k]-v[k+":com"] for k in SYS})]
print("single-row drops that reproduce the claim:",one)
print("  LLM max if any single row is dropped: min over rows",min(max(100*(base[k]-v[k+':com'])/483 for k in LLM) for v in V))
sol=collections.Counter(); vs=collections.Counter(); n=0
for a,b in itertools.combinations(V,2):
    for y in TY:
        if ok({k:base[k]-a[k+":com"]-b[k+":com"]+y[k+":com"] for k in SYS}): n+=1; sol[(a["pos"],b["pos"])]+=1; vs[y["pos"]]+=1
print("2-out/1-in solutions",n,"distinct pairs",len(sol))
odd=[104,167,1087,1619,1727]
print("pairs among the five 'another one' rows that fit:",[(p,c) for p,c in sol.items() if p[0] in odd and p[1] in odd])
print("their correctness:",{p:{k:int(T[p][k+':com']) for k in SYS} for p in odd})
print("-- natural 'bare thank-you' filters on the 262 non-swap class (c) rows")
c262=[t for t in L if t["naive"]=="call_gold" and t["kind"]!="swap"]
fl={"contains thank":lambda u:"thank" in u,"contains thank, no ?":lambda u:"thank" in u and "?" not in u,
 "starts with thanks/that/great/sounds":lambda u:bool(re.match(r"(thank|that|great|sounds|perfect|wow|ok)",u)),
 "starts thank|that sounds|great":lambda u:bool(re.match(r"(thank|that sounds|great)",u)),"len<60 and thank":lambda u:"thank" in u and len(u)<60,
 "thank|delicious|interesting|great quote":lambda u:bool(re.search(r"thank|delicious|sounds interesting|great quote",u)),
 "starts with (yes )?that|thank":lambda u:bool(re.match(r"(thank|that'?s|that sounds)",u))}
for nm,f in fl.items():
    keep=[t for t in c262 if not f(rows[t["pos"]]["utterance"].lower())]; s=[t for t in NL if t["kind"]!="swap"]+keep; c={k:100*sum(t[k+":com"] for t in s)/len(s) for k in SYS}
    print(f"   {nm:<42} keep {len(keep)} total {len(s)} ub {c['ub']:.1f} mb {c['mb']:.1f} LLM {min(c[k] for k in LLM):.1f}-{max(c[k] for k in LLM):.1f}", [t["pos"] for t in c262 if f(rows[t["pos"]]["utterance"].lower()) and t["mine"]=="gold"][:8],"missed ty",[t["pos"] for t in TY if not f(rows[t["pos"]]["utterance"].lower())][:8])
print("\n== ATTACK: score the 944 leaked rows against what the LAST turn calls for (no call / original assistant's call / gold / swapped gold)")
def fair(t,k):
    if t["mine"]=="no_call": return not t[k+":hit"]
    if t["mine"]=="other_call": return bool(t[k+":orig"])
    return t[k+":swp"] if t["kind"]=="swap" else t[k+":com"]
for nm,sel in [("all 944",L),("excl swap 871",[t for t in L if t["kind"]!="swap"])]:
    print("  ",nm," ".join(f"{k}:{sum(fair(t,k) for t in sel)}/{len(sel)}={100*sum(fair(t,k) for t in sel)/len(sel):.1f}" for k in SYS))
print("\n== share of each system's 'right' leaked rows where the gold is NOT what the last turn calls for")
for k in SYS:
    r=[t for t in L if t[k+":com"]]; bad=sum(t["mine"] in("no_call","other_call") for t in r); print(f"   {k:>10} {bad}/{len(r)} = {100*bad/len(r):.1f}%")
print("\n== unique sample_id sensitivity (first occurrence)")
def uq(s):
    d={}
    for t in s: d.setdefault(t["sid"],t)
    return list(d.values())
for nm,s in [("class a",[t for t in L if t["naive"]=="prose"]),("class b",[t for t in L if t["naive"]=="call_other"]),("class c",[t for t in L if t["naive"]=="call_gold"]),("valid C",C)]:
    u=uq(s); print("  ",nm,len(s),"->",len(u)," ".join(f"{k}:{100*sum(t[k+':com'] for t in u)/len(u):.1f}" for k in SYS))
print("\n== did the LLMs see the context? mean prompt tokens, leaked vs not")
for k,f in LLM.items():
    d={x["sample_id"]:x["features"]["prompt_tokens"] for x in jl(R+"llm/"+f+"/fair_hermes_eval_preds.jsonl")}
    x=[sum(len(c["key"])+len(str(c["value"]))+6 for c in rows[t["pos"]]["recent_context"]) for t in L]; y=[d[t["sid"]] for t in L]; mx=sum(x)/len(x); my=sum(y)/len(y)
    cov=sum((a-mx)*(b-my) for a,b in zip(x,y)); r=cov/(sum((a-mx)**2 for a in x)*sum((b-my)**2 for b in y))**.5
    print(f"   {k:>10} leaked {my:.0f} non-leaked {sum(d[t['sid']] for t in NL)/len(NL):.0f} corr(prompt tokens, context chars) on leaked {r:.3f}")
print("\n== where do the benchmark's own target spans point on leaked rows?")
only=par=tot=npar=0; rowonly=0
for t in L:
    r=rows[t["pos"]]; vals={c["key"]:str(c["value"]) for c in r["recent_context"]}; flag=False
    for p,sp in (r["target_spans"] or {}).items():
        tot+=1; isc=[("tool_call" in vals.get(s.get("ctx_key") or "","")) for s in sp]
        if sp and all(isc): only+=1; flag=True
        if any(isc): par+=1
    rowonly+=flag
print(f"   params with spans {tot}; with at least one span inside a <tool_call> row {par} ({100*par/tot:.1f}%); ONLY inside a <tool_call> row {only} ({100*only/tot:.1f}%); rows with >=1 such param {rowonly}/{len(L)} ({100*rowonly/len(L):.1f}%)")
