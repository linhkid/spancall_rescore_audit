import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_swap_a")
from common import *
import collections
L=json.load(open(OUT+"2_labels_swap.json")); res={}
for c in ("hermes","xlam"):
    K=json.load(open(OUT+f"2_key_{c}.json")); rows=rd(EV+CORP[c]+".jsonl")
    assert len(L[c])==50==len(K["rows"])
    cnt=collections.Counter(); cnt_order=collections.Counter(); detail=[]
    for k,(lab,i,bf) in enumerate(zip(L[c],K["rows"],K["benchmark_first"])):
        def m(o): return "benchmark" if (o=="1")==bf else "exchanged"
        if lab in("1","2"): v=m(lab); w=v
        elif lab.startswith("amb"):
            v="ambiguous"; w=m(lab[-1]) if lab[4]=="s" else "ambiguous"
        else: v=w="neither"
        cnt[v]+=1; cnt_order[w]+=1; detail.append({"k":k,"row":i,"sample_id":rows[i]["sample_id"],"label":lab,"mapped":v,"order_reading":w})
        if v in("benchmark","neither","ambiguous"): print(c,k,rows[i]["sample_id"],lab,v,w)
    res[c]={"population":K["population"],"counts":dict(cnt),"counts_if_symmetric_rows_are_read_in_order":dict(cnt_order),
            "benchmark_shown_first":sum(K["benchmark_first"]),"detail":detail}
    print(c,res[c]["counts"],res[c]["counts_if_symmetric_rows_are_read_in_order"],"benchmark shown first",sum(K["benchmark_first"]))
json.dump(res,open(OUT+"2_swap_blind_result.json","w"),indent=1,ensure_ascii=False)
