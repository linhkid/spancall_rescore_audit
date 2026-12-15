import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_hermes")
from common import *
import random
rows=jl(E+"fair_hermes_eval.jsonl"); recs=json.load(open(OUT+"rows_fair_hermes_eval.json"))
L=sorted([x for x in recs if x["stratum"]=="F" and x["leaked"]],key=lambda x:x["pos"])
assert len(L)==944
samp=random.Random(424242).sample(L,100)
json.dump([x["pos"] for x in samp],open(OUT+"blind_sample_positions.json","w"))
with open(OUT+"blind_sheet.txt","w") as f:
    for n,x in enumerate(samp):
        r=rows[x["pos"]]; ctx=r["recent_context"]
        T=sorted([c for c in ctx if c["key"].startswith("turn_")],key=lambda c:idx(c["key"])); P=sorted([c for c in ctx if c["key"].startswith("reply_")],key=lambda c:idx(c["key"]))
        f.write(f"### {n} pos={x['pos']} {'SWAP ' if x['kind']=='swap' else ''}tools={[t['name'] for t in r['tools']]}\n")
        for c in T+P: f.write(f"  {c['key']}: {re.sub(chr(10),' ',c['value'])[:420]}\n")
        g=r["ground_truth_calls"][0]
        f.write(f"  LAST USER: {r['utterance'][:600]}\n  GOLD: {g['tool_name']} {json.dumps(g['arguments'],ensure_ascii=False)[:420]}\n\n")
print(len(samp),collections.Counter(x["kind"] for x in samp))
