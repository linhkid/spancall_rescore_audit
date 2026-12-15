import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_swap_a")
from common import *
import importlib.util, collections
spec=importlib.util.spec_from_file_location("sc",AUD+"scripts/verify_swap_a/30_scores.py"); sc=importlib.util.module_from_spec(spec); spec.loader.exec_module(sc)
def sym(a,b):
    a,b=sorted((a.lower(),b.lower()))
    if (a,b) in {("a","b"),("x","y"),("m","n"),("p","q"),("first","second"),("s","t")}: return True
    return len(a)>1 and a[:-1]==b[:-1] and a[-1]=="1" and b[-1]=="2"
def num(v):
    try: return float(v)
    except Exception: return None
def pos(u,v):
    m=re.search(r"(?<![\w.])"+re.escape(str(v))+r"(?![\w]|\.\d)",u); return m.start() if m else None
tot=collections.Counter()
for split in ("full_hermes_eval","full_hermes_test_ood_schema","full_xlam_eval","full_xlam_test_ood_schema"):
    R=rd(EV+split+".jsonl"); P={s:rd(RES+f"{SC[s]}/preds_{split}_twostep.jsonl") for s in SC}; seen=set()
    for i,r in enumerate(R):
        if r["stratum"]!="F": continue
        t,a=gold(r); ks=[(p,q) for p in a for q in a if p<q and sym(p,q)]
        if len(ks)!=1: continue
        p,q=ks[0]; vp,vq=num(a[p]),num(a[q])
        if vp is None or vq is None or vp==vq or isinstance(a[p],bool): continue
        pp,pq=pos(r["utterance"],a[p]),pos(r["utterance"],a[q])
        if pp is None or pq is None: continue
        larger_first=(vp>vq)==(pp<pq)                        # in the sentence, the larger number is mentioned first
        k=("swap" if kind(r)=="swap" else "not swapped",("larger first" if larger_first else "smaller first"))
        key=(split,r["utterance"],t,k); 
        if key in seen: continue                              # count each distinct sentence once
        seen.add(key)
        for s in SC:
            pl=P[s][i].get("payload") if P[s][i].get("hit") else None
            if not pl or num(pl.get(p)) is None or num(pl.get(q)) is None: res="no usable call"
            else:
                first=p if pp<pq else q; other=q if first==p else p      # by name order, p is the first parameter
                follows=(num(pl[p])<num(pl[q]))==((vp<vq) if pp<pq else (vq<vp)) if {num(pl[p]),num(pl[q])}=={vp,vq} else None
                res="other values" if follows is None else ("first-named parameter gets first-mentioned value" if follows else "reversed")
            tot[(s,)+k+(res,)]+=1
for k,v in sorted(tot.items()): print(v,k)
json.dump({"|".join(k):v for k,v in tot.items()},open(OUT+"11_order_prior.json","w"),indent=1)
