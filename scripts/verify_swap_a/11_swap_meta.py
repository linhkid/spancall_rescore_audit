import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_swap_a")
from common import *
import collections
out={}
shown=0
for name,path in [("raw/"+f,RAW+f+".jsonl") for f in ["hermes_eval","xlam_eval","hermes_test_ood_schema","xlam_test_ood_schema"]]+[("tier1/"+s,EV+s+".jsonl") for s in CORP.values()]:
    rows=rd(path); c=collections.Counter()
    for r in rows:
        if kind(r)!="swap": continue
        c["swap_rows"]+=1
        c["stratum_"+r["stratum"]]+=1
        m=meta(r); sn=m.get("swap_negatives")
        t,a=gold(r); pa,pb=swap_params(r["sample_id"],a)[0]
        va,vb=str(a[pa]),str(a[pb])
        c["equal_values"]+= va.lower()==vb.lower()
        if not sn: c["no_swap_negatives_meta"]+=1; continue
        if isinstance(sn,str): sn=json.loads(sn)
        if pa not in sn or pb not in sn or not sn[pa] or not sn[pb]: c["meta_incomplete"]+=1; continue
        ra=sn[pa]["wrong_span_char"]; rb=sn[pb]["wrong_span_char"]   # where a's / b's value sat BEFORE the swap
        u=r["utterance"]
        la,lb=ra[1]-ra[0],rb[1]-rb[0]
        lo,hi=(ra,rb) if ra[0]<=rb[0] else (rb,ra)
        llo,lhi=lo[1]-lo[0],hi[1]-hi[0]
        # after the exchange the text at lo[0] has the length of hi, and the text of lo starts at lo0+lhi+(gap)
        first=u[lo[0]:lo[0]+lhi]
        s2=lo[0]+lhi+(hi[0]-lo[1]); second=u[s2:s2+llo]
        # text now standing where a's value stood / where b's value stood
        at_a,at_b=(first,second) if lo is ra else (second,first)
        ex = at_a.lower()==vb.lower() and at_b.lower()==va.lower()
        keep = at_a.lower()==va.lower() and at_b.lower()==vb.lower()
        if ex and not keep: c["a's place holds gold b's value (text exchanged, gold not)"]+=1
        elif keep and not ex: c["a's place holds gold a's value (gold follows text)"]+=1
        elif ex and keep: c["indistinguishable"]+=1
        else:
            c["other"]+=1
            if shown<8: shown+=1; print(name,r["sample_id"],{pa:va,pb:vb},ra,rb,repr(at_a),repr(at_b))
    out[name]=dict(c); print(name,json.dumps(dict(c),indent=1))
json.dump(out,open(OUT+"1b_swap_meta.json","w"),indent=1)
# the two rows that did not reconstruct: show the region that differs
rows=rd(RAW+"hermes_eval.jsonl"); by={}
for r in rows: by.setdefault(r["sample_id"],[]).append(r)
for sid in ["json_mode_singleturn::adaeda88-0267-4e2e-9796-b0e49917ee31::swap_type_status","json_mode_singleturn::adaeda88-0267-4e2e-9796-b0e49917ee31::swap_equipmentID_status"]:
    s=by[sid][0]; b=by[base_id(sid)][0]
    print("BASE",b["utterance"][250:900]); print("SWAP",s["utterance"][250:900]); print("GOLD",gold(s)[1]); print()
