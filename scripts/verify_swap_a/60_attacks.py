import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_swap_a")
from common import *
import importlib.util, collections, numpy as np
spec=importlib.util.spec_from_file_location("sc",AUD+"scripts/verify_swap_a/30_scores.py"); sc=importlib.util.module_from_spec(spec); spec.loader.exec_module(sc)
from spancall.eval.toolcall.evaluator import payload_equal, _deep_equal
Z="​"; F="�"; OTHER=re.compile(r"<\|[a-z_]+\|>|\[(?:SEP|PARAM|TOOL|CTX_ENUM|CTX_META|CLS|PAD|MASK)\]|＜｜|［",re.I)
def texts(o):
    if isinstance(o,str): yield o
    elif isinstance(o,dict):
        for k,v in o.items(): yield str(k); yield from texts(v)
    elif isinstance(o,list):
        for v in o: yield from texts(v)
def cnt(o): 
    s="".join(texts(o)); return s.count(Z)+s.count(F)
out={}
for c in CORP:
    S,R,P,BY=sc.load(c); n=len(R); o=out[c]={}
    print("=====",c)
    # ---- A4: what was injected, how often, and where
    adv=[i for i in range(n) if R[i]["stratum"]=="A" and sc.classify_eval_cohort(R[i])=="A_adv"]
    raw=collections.defaultdict(list)
    for r in rd(RAW+f"{c}_eval.jsonl"): raw[r["sample_id"]].append(r)
    q=collections.Counter(); mk=collections.Counter(); per=collections.Counter()
    for i in adv:
        r=R[i]; m=meta(r); u=cnt(r["utterance"]); x=cnt([v.get("value") for v in r["recent_context"] or []]); kx=cnt([v.get("key") for v in r["recent_context"] or []]); t=cnt(r["tools"]); g=cnt(r["ground_truth_calls"])
        per[f"utterance={u} context_value={x} context_key={kx} tools={t} gold={g}"]+=1
        mk[(repr(m.get("injected_marker")),str(m.get("injection_target")))]+=1
        q["other reserved marker present"]+= bool(OTHER.search("".join(texts([r["utterance"],[v.get("value") for v in r["recent_context"] or []]]))))
        b=[v for v in raw.get(r["sample_id"].split("::r7")[0],[]) if "::r7" not in v["sample_id"]]
        q["base row in raw file"]+=bool(b)
        if b:
            st=lambda s:s.replace(Z,"").replace(F,"")
            q["base: same gold"]+=any(gold(v)==gold(r) for v in b)
            q["base: utterance equal after removing the character"]+=any(st(v["utterance"])==st(r["utterance"]) for v in b)
            q["base stratum F"]+=any(v["stratum"]=="F" for v in b); q["base stratum A"]+=any(v["stratum"]=="A" for v in b)
    print("A4 n",len(adv),"per-row counts",dict(per)); print("   marker/target",dict(mk)); print("   ",dict(q))
    nonadv=[i for i in range(n) if i not in set(adv)]
    print("   non-adv rows holding either character:",sum(cnt([R[i]["utterance"],R[i]["recent_context"]])>0 for i in nonadv),"of",len(nonadv))
    o["A4"]={"n":len(adv),"per":dict(per),"markers":{str(k):v for k,v in mk.items()},"checks":dict(q)}
    # ---- S1 coverage for Tier 1
    sw=[i for i in range(n) if kind(R[i])=="swap"]
    cov=[i for i in sw if any("::swap_" not in v["sample_id"] for v in raw.get(base_id(R[i]["sample_id"]),[]))]
    print("S1: Tier 1 swap rows whose base is in",c+"_eval:",len(cov),"of",len(sw))
    rawsw={}
    for sid,l in raw.items():
        if "::swap_" in sid: rawsw[sid]=l[0]
    print("    Tier 1 swap rows found in the raw file with same gold and utterance:",sum(R[i]["sample_id"] in rawsw and gold(rawsw[R[i]["sample_id"]])==gold(R[i]) and rawsw[R[i]["sample_id"]]["utterance"]==R[i]["utterance"] for i in sw),"of",len(sw))
    o["S1_tier1_with_base"]=[len(cov),len(sw)]
    # ---- S2: leaked versus not leaked swap rows; strict equality instead of payload_equal
    def leaked(r):
        t,a=gold(r)
        for v in r["recent_context"] or []:
            if str(v.get("key","")).startswith("reply_"):
                for m in re.finditer(r"<tool_call>(.*?)</tool_call>",str(v.get("value")),flags=re.S):
                    try: j=json.loads(m.group(1).strip())
                    except Exception: continue
                    if j.get("name")==t and _deep_equal(j.get("arguments"),a): return True
        return False
    lk={i for i in sw if leaked(R[i])}
    print("S2: leaked swap rows",len(lk),"of",len(sw))
    o["leaked_swap"]=[len(lk),len(sw)]; o["S2_split"]={}
    for s in SYS:
        row=[]
        for grp in (sorted(lk),[i for i in sw if i not in lk]):
            if not grp: row.append("-"); continue
            b=x=0
            for i in grp:
                t,a=gold(R[i]); sch=sc.find_tool_schema(S[i],t); g2=swapped(a,*swap_params(R[i]["sample_id"],a)[0])
                b+=sc.exact(P[s][i],t,a,sch); x+=sc.exact(P[s][i],t,g2,sch)
            row.append(f"bench {b}/{len(grp)}={b/len(grp)*100:.1f} exch {x}={x/len(grp)*100:.1f}")
        strict=sum(bool(P[s][i].get("hit")) and P[s][i]["tool_name"]==gold(R[i])[0] and json.dumps(P[s][i]["payload"],sort_keys=True)==json.dumps(gold(R[i])[1],sort_keys=True) for i in sw)
        strictx=sum(bool(P[s][i].get("hit")) and P[s][i]["tool_name"]==gold(R[i])[0] and json.dumps(P[s][i]["payload"],sort_keys=True)==json.dumps(swapped(gold(R[i])[1],*swap_params(R[i]["sample_id"],gold(R[i])[1])[0]),sort_keys=True) for i in sw)
        o["S2_split"][s]=row; print(f"   {s:42s} leaked: {row[0]:38s} | not leaked: {row[1]:38s} | strict JSON equality bench {strict} exch {strictx}")
json.dump(out,open(OUT+"7_attacks.json","w"),indent=1)
