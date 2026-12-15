import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_swap_a")
from common import *
H=rd(EV+CORP["hermes"]+".jsonl"); hp=json.load(open(OUT+"6_key_hermes.json"))["rows"]
for k in (2,14,22): print(f"#{k}",H[hp[k]]["utterance"][900:2500],"\n")
X=rd(EV+CORP["xlam"]+".jsonl"); xp=json.load(open(OUT+"6_key_xlam.json"))["rows"]
r=X[xp[10]]; t,a=gold(r); td=next(x for x in r["tools"] if x["name"]==t)
for p in td["parameters"]: print(p["name"],repr(p.get("default")),"|",p.get("description"))
d=next(p["default"] for p in td["parameters"] if p["name"]=="next"); g=a["next"]
print("token equals default:",d==g, "lengths",len(d),len(g)); 
i=next((i for i,(x,y) in enumerate(zip(d,g)) if x!=y),None); print("first difference at",i, d[max(0,(i or 0)-8):(i or 0)+12], g[max(0,(i or 0)-8):(i or 0)+12])
r=X[xp[2]]; print([ (p["name"],p.get("default")) for p in next(x for x in r["tools"] if x["name"]=="project_investment_growth")["parameters"]])
