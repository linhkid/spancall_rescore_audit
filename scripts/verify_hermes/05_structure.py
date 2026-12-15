import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_hermes")
from common import *
recs=json.load(open(OUT+"rows_fair_hermes_eval.json")); rows=jl(E+"fair_hermes_eval.jsonl")
L=[x for x in recs if x["stratum"]=="F" and x["leaked"]]
def cls(x): return "prose" if not x["hi_has_call"] else ("call_gold" if x["hi_is_gold"] else "call_other")
for x in L:
    x["cls"]=cls(x)                       # the rule exactly as defined in the task
    x["bal"]=x["n_prose"]-x["n_turn"]     # 0 = every earlier user turn has its prose answer in ctx
print("N",len(L)); print("naive class",collections.Counter(x["cls"] for x in L))
print("by kind"); 
for k in ["natural","case","shuffle","swap"]: print("  ",k,dict(collections.Counter(x["cls"] for x in L if x["kind"]==k)))
print("balance (n_prose - n_turn) x class",sorted(collections.Counter((x["cls"],x["bal"]) for x in L).items()))
print("shape (n_turn,n_prose,n_calls) x class")
for k,v in sorted(collections.Counter((x["cls"],x["bal"],x["n_turn"],x["n_prose"],x["n_calls"]) for x in L).items()): print("  ",v,k)
lab={o["pos"]:o for o in json.load(open(OUT+"blind_labels_100.json"))["labels"]}
m={"prose":"no_call","call_gold":"gold","call_other":"other_call"}
conf=collections.Counter((lab[x["pos"]]["label"],m[x["cls"]]) for x in L if x["pos"] in lab)
print("\nCONFUSION blind label (rows) x naive structure (cols)")
cols=["gold","other_call","no_call"]
for a in cols: print("  ",a.ljust(11),[conf[(a,b)] for b in cols])
ag=sum(conf[(a,a)] for a in cols); print("agreement",ag,"/ 100; excluding swap:",sum(lab[x["pos"]]["label"]==m[x["cls"]] for x in L if x["pos"] in lab and x["kind"]!="swap"),"/",sum(x["pos"] in lab and x["kind"]!="swap" for x in L))
for x in L:
    if x["pos"] in lab and lab[x["pos"]]["label"]!=m[x["cls"]]:
        print("  DISAGREE pos",x["pos"],x["kind"],"blind",lab[x["pos"]]["label"],"struct",x["cls"],"bal",x["bal"],"|",lab[x["pos"]]["reason"],"| U:",rows[x["pos"]]["utterance"][:120])
json.dump([{k:x[k] for k in ("pos","sid","kind","cls","bal","n_turn","n_prose","n_calls","hi_idx","hi_call")} for x in L],open(OUT+"structure_naive.json","w"))
