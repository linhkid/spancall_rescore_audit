import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_swap_a")
from common import *
import collections, importlib.util
spec=importlib.util.spec_from_file_location("sc",AUD+"scripts/verify_swap_a/30_scores.py"); sc=importlib.util.module_from_spec(spec); spec.loader.exec_module(sc)
L=json.load(open(OUT+"6_labels_A.json")); res={}
for c in CORP:
    pick=json.load(open(OUT+f"6_key_{c}.json"))["rows"]; lab=[L[c][str(k)] for k in range(30)]
    cnt=collections.Counter(l for l,_ in lab); code=sum(l=="N" and t=="code" for l,t in lab)
    S,R,P,BY=sc.load(c); by={}
    for s in SYS:
        o=collections.Counter()
        for (l,_),i in zip(lab,pick):
            p=P[s][i]; ok=sc.exact(p,*gold(R[i]),sc.find_tool_schema(S[i],gold(R[i])[0]))
            o[l+("_correct" if ok else "_wrong" if p.get("hit") else "_none")]+=1
        by[s]=dict(sorted(o.items()))
    res[c]={"n":30,"derivable":cnt["D"],"needs_inference":cnt["N"],"not_derivable":cnt["X"],"needs_inference_only_for_a_currency_or_language_code":code,"outcomes":by}
    print(c,{k:v for k,v in res[c].items() if k!="outcomes"})
    for s in SYS: print("   ",s,by[s])
json.dump(res,open(OUT+"6_A_label_counts.json","w"),indent=1)
