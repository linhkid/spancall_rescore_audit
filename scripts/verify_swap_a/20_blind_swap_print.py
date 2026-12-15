import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_swap_a")
from common import *
corpus=sys.argv[1]; lo=int(sys.argv[2]); hi=int(sys.argv[3])
rows=rd(EV+CORP[corpus]+".jsonl")
pop=[i for i,r in enumerate(rows) if r["stratum"]=="F" and kind(r)=="swap"]     # sorted by row position
pick=random.Random(424242).sample(pop,50)
flip=random.Random("order-"+corpus+"-7719")                                      # presentation order, independent of the draw
order=[flip.random()<0.5 for _ in pick]                                          # True -> benchmark shown first
json.dump({"population":len(pop),"rows":pick,"benchmark_first":order},open(OUT+f"2_key_{corpus}.json","w"))   # never printed
print("population",len(pop),"drawn",len(pick),"distinct",len(set(pick)))
def win(u,vals):
    if len(u)<=900: return u
    pos=[]
    for v in vals:
        for m in re.finditer(re.escape(str(v)),u,flags=re.I): pos.append((m.start(),m.end()))
    segs=[]
    for s,e in sorted(pos):
        s2,e2=max(0,s-170),min(len(u),e+170)
        if segs and s2<=segs[-1][1]: segs[-1][1]=max(segs[-1][1],e2)
        else: segs.append([s2,e2])
    return " [...] ".join(u[s:e] for s,e in segs)[:2600]
for k in range(lo,hi):
    r=rows[pick[k]]; t,a=gold(r); pa,pb=swap_params(r["sample_id"],a)[0]
    td=next(x for x in r["tools"] if x["name"]==t)
    ps={p["name"]:p for p in td["parameters"]}
    A={pa:a[pa],pb:a[pb]}; B={pa:a[pb],pb:a[pa]}
    o1,o2=(A,B) if order[k] else (B,A)
    print(f"\n#{k} TOOL {t}: {(td.get('description') or '')[:140]}")
    for p in (pa,pb): print(f"   param {p} ({ps[p].get('param_type')}): {(ps[p].get('description') or '')[:150]}")
    print("   TEXT:",win(r["utterance"],(a[pa],a[pb])))
    print("   (1)",json.dumps(o1,ensure_ascii=False)); print("   (2)",json.dumps(o2,ensure_ascii=False))
