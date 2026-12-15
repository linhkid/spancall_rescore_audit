# Survey of formats in fair_hermes_eval context rows, before writing the detector.
import json, re, collections
E="/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/eval_v4/"
rows=[json.loads(l) for l in open(E+"fair_hermes_eval.jsonl")]
F=[r for r in rows if r["stratum"]=="F"]
print("F",len(F))
def kind(r):
    m=r["metadata"]; ch=m.get("aug_chain") or []; ch=[ch] if isinstance(ch,str) else list(ch)
    ch=set(ch)|({m["aug_type"]} if m.get("aug_type") else set()); i=r["sample_id"]
    if "adversarial_r7" in ch or "::r7" in i: return "r7"
    if "swap_f" in ch or "::swap_" in i: return "swap"
    if "paraphrase_f" in ch or i.endswith("::case"): return "case"
    if "shuffle_f" in ch: return "shuffle"
    return "natural"
print("kinds F",collections.Counter(kind(r) for r in F)); print("kinds A",collections.Counter(kind(r) for r in rows if r["stratum"]=="A"))
print("config F",collections.Counter(r["metadata"]["config"] for r in F))
print("mode F",collections.Counter(r["metadata"]["mode"] for r in F))
print("aug_type values",collections.Counter((r["metadata"].get("aug_type"),str(r["metadata"].get("aug_chain"))) for r in F))
# how does 'tool_call' text appear in reply rows
pat=collections.Counter(); ex={}
for r in F:
    for x in r["recent_context"] or []:
        v=str(x["value"])
        if not x["key"].startswith("reply_"): 
            if "tool_call" in v or '"arguments"' in v: pat["NONREPLY has tool_call/arguments"]+=1
            continue
        n_open=len(re.findall(r"<tool_call>",v)); n_close=len(re.findall(r"</tool_call>",v)); n_block=len(re.findall(r"<tool_call>.*?</tool_call>",v,re.S))
        outside=re.sub(r"<tool_call>.*?</tool_call>","",v,flags=re.S).strip()
        k=(n_open,n_close,n_block,"outside_text" if outside else "no_outside")
        if n_open==0 and n_close==0: k=("prose",'"arguments"' in v or "'arguments'" in v, "tool_response" in v)
        pat[k]+=1; ex.setdefault(k,(r["sample_id"],v[:700]))
for k,v in pat.most_common(): print(v,k)
for k in pat:
    if k in ex and (k[0]!="prose" or k[1]or k[2]): print("\n==",k,ex[k][0]); print(ex[k][1])
print("\nrows with any context",sum(bool(r["recent_context"]) for r in F),"by config",collections.Counter(r["metadata"]["config"] for r in F if r["recent_context"]))
d=collections.Counter(r["sample_id"] for r in rows); print("duplicate ids",sum(v-1 for v in d.values()),"over",sum(v>1 for v in d.values()))
bys=collections.defaultdict(list)
for r in rows: bys[r["sample_id"]].append(r)
same=sum(all(json.dumps({k:v for k,v in a.items()},sort_keys=True)==json.dumps(g[0],sort_keys=True) for a in g) for g in bys.values() if len(g)>1)
print("dup groups fully identical",same)
for s,g in bys.items():
    if len(g)>1 and any(json.dumps(a,sort_keys=True)!=json.dumps(g[0],sort_keys=True) for a in g):
        diff=[k for k in g[0] if any(a[k]!=g[0][k] for a in g)]; print("  differs",s,[kind(a) for a in g],[a["stratum"] for a in g],diff)
