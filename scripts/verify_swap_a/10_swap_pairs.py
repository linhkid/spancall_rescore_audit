import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_swap_a")
from common import *
import collections
def wb(text,val):
    """own re-implementation: word-bounded, case-insensitive occurrences"""
    if not val: return []
    return [(m.start(),m.end()) for m in re.finditer(r"(?<!\w)"+re.escape(val)+r"(?!\w)", text, flags=re.I)]
res={}
examples=[]
for f in ["hermes_eval","xlam_eval","hermes_test_ood_schema","xlam_test_ood_schema"]:
    rows=rd(RAW+f+".jsonl")
    byid=collections.defaultdict(list)
    for r in rows: byid[r["sample_id"]].append(r)
    sw=[r for r in rows if "::swap_" in r["sample_id"]]
    sw2=[r for r in rows if kind(r)=="swap"]
    c=collections.Counter()
    c["swap_rows_by_id"]=len(sw); c["swap_rows_by_kind"]=len(sw2)
    for r in sw:
        ncalls=len(r["ground_truth_calls"])
        if ncalls!=1: c["swap_row_not_one_gold_call"]+=1
        t,a=gold(r)
        hits=swap_params(r["sample_id"],a)
        c[f"n_param_splits={len(hits)}"]+=1
        bs=byid.get(base_id(r["sample_id"]),[])
        bs=[b for b in bs if "::swap_" not in b["sample_id"]]
        if not bs: c["no_base_row_in_file"]+=1; continue
        c["with_base"]+=1
        if len(bs)>1: c["with_several_base_rows"]+=1
        gs=[gold(b) for b in bs]; us=[b["utterance"] for b in bs]
        if len({json.dumps(g,sort_keys=True) for g in gs})>1: c["base_rows_disagree_on_gold"]+=1
        if len(set(us))>1: c["base_rows_disagree_on_utterance"]+=1
        same_gold=[ (t,a)==g for g in gs ]
        same_call=[ json.dumps(r["ground_truth_calls"][0],sort_keys=True)==json.dumps(b["ground_truth_calls"][0],sort_keys=True) for b in bs]
        same_utt=[ r["utterance"]==u for u in us ]
        c["gold_identical_to_every_base"]+=all(same_gold); c["gold_identical_to_some_base"]+=any(same_gold)
        c["gold_call_json_identical"]+=all(same_call)
        c["utterance_identical_to_some_base"]+=any(same_utt)
        c["utterance_differs_from_every_base"]+=(not any(same_utt))
        if hits:
            pa,pb=hits[0]
            g_ex=swapped(a,pa,pb)
            if any((t,g_ex)==g for g in gs): c["gold_is_exchanged_version_of_base(incl equal values)"]+=1
            va,vb=a[pa],a[pb]
            if va==vb or str(va).lower()==str(vb).lower(): c["two_values_equal"]+=1
            # is the swap row's utterance = base utterance with first occurrences of both values exchanged?
            ok=False
            for u in us:
                oa,ob=wb(u,str(va)),wb(u,str(vb))
                if oa and ob:
                    x,y=oa[0],ob[0]
                    lo,hi=(x,y) if x[0]<=y[0] else (y,x)
                    if lo[1]<=hi[0]:
                        v=u[:lo[0]]+u[hi[0]:hi[1]]+u[lo[1]:hi[0]]+u[lo[0]:lo[1]]+u[hi[1]:]
                        ok|=(v==r["utterance"])
            c["utterance_is_base_with_two_values_exchanged"]+=ok
            if not ok and len(examples)<12: examples.append((f,r["sample_id"],us[0][:300],r["utterance"][:300],{pa:va,pb:vb}))
        # recent_context / tools the same?
    res[f]=dict(c)
    print(f, json.dumps(dict(c),indent=1))
tot=collections.Counter()
for f in res: tot.update(res[f])
print("TOTAL",json.dumps(dict(tot),indent=1))
for e in examples: print(json.dumps(e,ensure_ascii=False))
json.dump({"per_file":res,"total":dict(tot)},open(OUT+"1_swap_pairs.json","w"),indent=1)
