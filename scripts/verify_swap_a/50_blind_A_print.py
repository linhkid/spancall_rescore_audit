import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_swap_a")
from common import *
from spancall.lean.eval_p1 import classify_eval_cohort
corpus=sys.argv[1]; lo=int(sys.argv[2]); hi=int(sys.argv[3])
rows=rd(EV+CORP[corpus]+".jsonl")
pop=[i for i,r in enumerate(rows) if r["stratum"]=="A" and classify_eval_cohort(r)=="A_clean"]
pick=random.Random(424242).sample(pop,30)
json.dump({"population":len(pop),"rows":pick,"ids":[rows[i]["sample_id"] for i in pick]},open(OUT+f"6_key_{corpus}.json","w"))
print("population",len(pop),"drawn",len(pick),"distinct",len(set(pick)))
def clip(s,n): s=s if isinstance(s,str) else json.dumps(s,ensure_ascii=False); return s if len(s)<=n else s[:n*2//3]+" [... %d chars ...] "%(len(s)-n)+s[-n//3:]
for k in range(lo,hi):
    r=rows[pick[k]]; t,a=gold(r); td=next(x for x in r["tools"] if x["name"]==t)
    print(f"\n#{k} {r['sample_id'][:40]} TOOL {t}: {(td.get('description') or '')[:160]}  [{len(r['tools'])} tools]")
    for p in td["parameters"]:
        print("    -",p["name"],p.get("param_type"),"req" if p.get("required") else "opt",("default=%r"%p.get("default") if p.get("default") is not None else ""),("enum=%s"%json.dumps(p.get("enum"),ensure_ascii=False)[:160] if p.get("enum") else ""),(p.get("description") or "")[:170])
    print("    TEXT:",clip(r["utterance"],1500))
    for cx in r["recent_context"] or []: print("    CTX",cx.get("key"),":",clip(cx.get("value"),420))
    print("    NOW:",r.get("current_time_iso"))
    print("    GOLD:",clip(a,1300))
