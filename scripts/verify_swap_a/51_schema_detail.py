import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_swap_a")
from common import *
for corpus in ("hermes","xlam"):
    rows=rd(EV+CORP[corpus]+".jsonl"); pick=json.load(open(OUT+f"6_key_{corpus}.json"))["rows"]
    print("=====",corpus,"tool keys",sorted(rows[pick[0]]["tools"][0].keys()),"param keys",sorted(rows[pick[0]]["tools"][0]["parameters"][0].keys()))
    for k,i in enumerate(pick):
        r=rows[i]; t,a=gold(r); td=next(x for x in r["tools"] if x["name"]==t)
        cx=[p for p in td["parameters"] if p.get("param_type") in("array","object")]
        extra={x:td[x] for x in td if x not in("name","description","parameters","risk_tier") and td[x]}
        if cx or extra:
            print(f"#{k} {t}", "EXTRA",json.dumps(extra,ensure_ascii=False)[:500])
            for p in cx: print("    ",json.dumps({x:p[x] for x in p if p[x] not in (None,[],"",{})},ensure_ascii=False)[:420])
