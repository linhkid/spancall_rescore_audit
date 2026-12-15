import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_hermes")
from common import *
rows=jl(E+"fair_hermes_eval.jsonl"); st=json.load(open(OUT+"structure_naive.json"))
which=sys.argv[1]
def ctxs(r,n=200):
    c=sorted(r["recent_context"],key=lambda c:(c["key"].startswith("reply_"),idx(c["key"]))); return " / ".join(f"{q['key']}:{re.sub(chr(10),' ',q['value'])[:n]}" for q in c)
if which=="bal":
    for x in st:
        if x["bal"]!=0: r=rows[x["pos"]]; print(f"[{x['pos']} {x['kind']} {x['cls']} t{x['n_turn']} p{x['n_prose']} c{x['n_calls']}] U: {r['utterance'][:200]}\n     GOLD {json.dumps(r['ground_truth_calls'][0]['arguments'],ensure_ascii=False)[:150]}\n     CTX {ctxs(r,130)}")
if which=="prose":
    g=collections.defaultdict(list)
    for x in st:
        if x["cls"]=="prose": g[rows[x["pos"]]["utterance"].lower().strip()].append(x["pos"])
    print("unique",len(g),"rows",sum(map(len,g.values())))
    for u,p in sorted(g.items(),key=lambda t:-len(t[1])): print(len(p),p[0],"|",u[:260])
if which=="gold":
    g=collections.defaultdict(list)
    for x in st:
        if x["cls"]=="call_gold" and x["bal"]==0 and x["kind"]!="swap": g[(rows[x["pos"]]["utterance"].lower().strip(),json.dumps(rows[x["pos"]]["ground_truth_calls"][0]["arguments"],sort_keys=True,ensure_ascii=False))].append(x["pos"])
    print("unique",len(g),"rows",sum(map(len,g.values())))
    for (u,a),p in sorted(g.items(),key=lambda t:-len(t[1])): print(len(p),p[0],"|",u[:210],"=>",a[:170])
if which=="other":
    g=collections.defaultdict(list)
    for x in st:
        if x["cls"]=="call_other": g[(rows[x["pos"]]["utterance"].lower().strip(),json.dumps(x["hi_call"],sort_keys=True,ensure_ascii=False))].append(x["pos"])
    print("unique",len(g),"rows",sum(map(len,g.values())))
    for (u,a),p in sorted(g.items(),key=lambda t:-len(t[1])): print(len(p),p[0],"|",u[:150],"=>",a[:130],"| gold",json.dumps(rows[p[0]]["ground_truth_calls"][0]["arguments"],ensure_ascii=False)[:80])
