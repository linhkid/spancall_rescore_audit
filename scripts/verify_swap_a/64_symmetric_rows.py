import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_swap_a")
from common import *
def sym(a,b):
    a,b=sorted((a.lower(),b.lower()))
    if (a,b) in {("a","b"),("x","y"),("m","n"),("p","q"),("first","second"),("s","t")}: return True
    return len(a)>1 and a[:-1]==b[:-1] and a[-1]=="1" and b[-1]=="2"
for c,split in (("xlam","fair_xlam_eval"),("xlam","full_xlam_test_ood_schema"),("hermes","full_hermes_test_ood_schema")):
    R=rd(EV+split+".jsonl"); P={s:rd(RES+f"{SC[s]}/preds_{split}_twostep.jsonl") for s in SC}
    print("=====",split)
    for i,r in enumerate(R):
        if kind(r)!="swap" or r["stratum"]!="F": continue
        t,a=gold(r); pr=swap_params(r["sample_id"],a)[0]
        if not sym(*pr): continue
        td=next(x for x in r["tools"] if x["name"]==t)
        print(f"{r['sample_id'][-48:]} | param order {[p['name'] for p in td['parameters']]} | {r['utterance'][:150]!r} | gold {json.dumps(a,ensure_ascii=False)[:110]} | ub {json.dumps(P['ub'][i]['payload'],ensure_ascii=False)[:90] if P['ub'][i]['hit'] else None} | mb {json.dumps(P['mb'][i]['payload'],ensure_ascii=False)[:90] if P['mb'][i]['hit'] else None} | ctx {len(r['recent_context'] or [])} {[v.get('key') for v in r['recent_context'] or []][:5]}")
