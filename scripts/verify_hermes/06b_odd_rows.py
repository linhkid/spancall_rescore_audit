import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_hermes")
from common import *
rows=jl(E+"fair_hermes_eval.jsonl"); st={x["pos"]:x for x in json.load(open(OUT+"structure_naive.json"))}
def show(p,n=330):
    r=rows[p]; x=st[p]; print(f"\n[{p} {x['kind']} {x['cls']} bal{x['bal']} t{x['n_turn']} p{x['n_prose']} c{x['n_calls']}] tools={[t['name'] for t in r['tools']]}")
    for q in sorted(r["recent_context"],key=lambda c:(c["key"].startswith("reply_"),idx(c["key"]))): print("   ",q["key"],"|",re.sub("\n"," ",q["value"])[:n])
    print("    LAST USER |",r["utterance"]); print("    GOLD |",json.dumps(r["ground_truth_calls"][0]["arguments"],ensure_ascii=False))
for p in [571,104,167,1087,1619,1727,933,281]: show(p)
print("\n\n#### all call_gold rows with 2 calls (repeat of the gold)"); print([x["pos"] for x in st.values() if x["cls"]=="call_gold" and x["n_calls"]>1])
print("#### call_gold bal0 with n_turn=2,n_prose=2,n_calls=1:",[x["pos"] for x in st.values() if x["cls"]=="call_gold" and x["bal"]==0 and x["n_turn"]==2])
for x in st.values():
    if x["cls"]=="call_gold" and x["bal"]==0 and x["n_turn"]==2 and x["pos"] not in (571,): show(x["pos"],160)
