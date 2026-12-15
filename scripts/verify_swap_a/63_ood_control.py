import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_swap_a")
from common import *
import importlib.util, collections
spec=importlib.util.spec_from_file_location("sc",AUD+"scripts/verify_swap_a/30_scores.py"); sc=importlib.util.module_from_spec(spec); spec.loader.exec_module(sc)
spec2=importlib.util.spec_from_file_location("sy",AUD+"scripts/verify_swap_a/62_symmetric.py")
def sym(a,b):
    a,b=sorted((a.lower(),b.lower()))
    if (a,b) in {("a","b"),("x","y"),("m","n"),("p","q"),("first","second"),("s","t")}: return True
    return len(a)>1 and a[:-1]==b[:-1] and a[-1]=="1" and b[-1]=="2"
out={}
for c in CORP:
    for split,rawf in ((CORP[c],f"{c}_eval"),(f"full_{c}_eval",f"{c}_eval"),(f"full_{c}_test_ood_schema",f"{c}_test_ood_schema")):
        S,R=sc.load_samples(EV+split+".jsonl")
        P={s:rd(RES+f"{SC[s]}/preds_{split}_twostep.jsonl") for s in SC}
        for s in SC: assert [p["sample_id"] for p in P[s]]==[r["sample_id"] for r in R]
        ids={r["sample_id"] for r in rd(RAW+rawf+".jsonl") if "::swap_" not in r["sample_id"]}
        sw=[i for i,r in enumerate(R) if kind(r)=="swap" and r["stratum"]=="F"]
        groups={"all swap rows":sw,"base row in the same raw file":[i for i in sw if base_id(R[i]["sample_id"]) in ids],"base row not in it":[i for i in sw if base_id(R[i]["sample_id"]) not in ids],
                "interchangeable names":[i for i in sw if sym(*swap_params(R[i]["sample_id"],gold(R[i])[1])[0])]}
        print("==",split)
        for g,idx in groups.items():
            if not idx: print(f"   {g:32s} n=0"); continue
            line=[]
            for s in SC:
                b=x=nc=0
                for i in idx:
                    t,a=gold(R[i]); sch=sc.find_tool_schema(S[i],t)
                    b+=sc.exact(P[s][i],t,a,sch); x+=sc.exact(P[s][i],t,swapped(a,*swap_params(R[i]["sample_id"],a)[0]),sch); nc+=not P[s][i].get("hit")
                out[f"{split}|{g}|{s}"]=[b,x,nc,len(idx)]; line.append(f"{s}: benchmark {b} ({b/len(idx)*100:.1f}%) sentence {x} ({x/len(idx)*100:.1f}%) no call {nc}")
            print(f"   {g:32s} n={len(idx):4d} | "+" | ".join(line))
json.dump(out,open(OUT+"10_ood_control.json","w"),indent=1)
