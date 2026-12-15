import json, collections, re, ast
E="/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/eval_v4/"
R="/Users/linhnguyen/Documents/Work/Research/spancall_all/spancall/results/v4_eval/"
TC=re.compile(r"<tool_call>(.*?)</tool_call>",re.S)
for s in ["fair_hermes_eval","fair_xlam_eval"]:
    rows=[json.loads(l) for l in open(E+s+".jsonl")]
    F=[r for r in rows if r["stratum"]=="F"]
    print("=====",s)
    print("ctx keys",collections.Counter(re.sub(r"\d+","N",c["key"]) for r in F for c in r["recent_context"]))
    print("rows with any ctx",sum(bool(r["recent_context"]) for r in F))
    print("rows w/ '<tool_call' anywhere in ctx",sum(any("<tool_call" in str(c["value"]) for c in r["recent_context"]) for r in F))
    print("   by key type",collections.Counter(re.sub(r"\d+","N",c["key"]) for r in F for c in r["recent_context"] if "<tool_call" in str(c["value"])))
    print("rows w/ '<tool_call' in utterance",sum("<tool_call" in r["utterance"] for r in F))
    st=collections.Counter(); ex={}
    for r in F:
        for c in r["recent_context"]:
            v=str(c["value"])
            if "<tool_call" not in v: continue
            no=v.count("<tool_call>"); nc=v.count("</tool_call>")
            st[("open/close",no,nc)]+=1
            for b in TC.findall(v):
                b=b.strip()
                try: o=json.loads(b); k="json"
                except Exception:
                    try: o=ast.literal_eval(b); k="pyliteral"
                    except Exception: o=None; k="unparsed"
                st[k]+=1
                if isinstance(o,dict): st[("keys",tuple(sorted(o)))]+=1; st[("argtype",type(o.get("arguments")).__name__)]+=1
                if k!="json": ex.setdefault(k,[]).append(b[:300])
    for k,v in st.most_common(): print("  ",k,v)
    for k,v in ex.items(): print("  EX",k,len(v)); [print("     ",x) for x in v[:5]]
    # duplicates
    byid=collections.defaultdict(list)
    for i,r in enumerate(rows): byid[r["sample_id"]].append(i)
    d={k:v for k,v in byid.items() if len(v)>1}
    print("dup ids",len(d),"extra rows",sum(len(v)-1 for v in d.values()), "strata",collections.Counter(rows[v[0]]["stratum"] for v in d.values()))
    same=collections.Counter()
    for k,v in d.items():
        a=rows[v[0]]
        for j in v[1:]:
            b=rows[j]
            same[(a["stratum"],b["stratum"],"utt",a["utterance"]==b["utterance"],"gold",a["ground_truth_calls"]==b["ground_truth_calls"],"ctx",a["recent_context"]==b["recent_context"],"tools",a["tools"]==b["tools"])]+=1
    print(same)
    print(list(d.items())[:5])
    for b in ["spancall_v4_ultrabert_32k","spancall_v4_modernbert_8k"]:
        P=[json.loads(l) for l in open(R+b+"/preds_"+s+"_twostep.jsonl")]
        assert len(P)==len(rows) and all(p["sample_id"]==r["sample_id"] for p,r in zip(P,rows)), "order"
        print(b,"hit x payload-not-None (F)",collections.Counter((p["hit"],p["payload"] is not None,p["payload_partial"] is not None, p["tool_name"] is not None) for p,r in zip(P,rows) if r["stratum"]=="F"))
        # duplicates have equal predictions?
        print("   dup preds equal",collections.Counter((P[v[0]]["hit"],P[j]["hit"],P[v[0]]["payload"]==P[j]["payload"]) for v in d.values() for j in v[1:]))
    import os
    for slug in sorted(os.listdir(R+"llm")):
        L={}
        for l in open(R+"llm/"+slug+"/"+s+"_preds.jsonl"):
            p=json.loads(l); L[p["sample_id"]]=p
        miss=[r["sample_id"] for r in rows if r["sample_id"] not in L]
        print(slug,"missing",len(miss),"hit/payload (F rows)",collections.Counter((L[r["sample_id"]]["hit"],L[r["sample_id"]]["payload"] is not None) for r in F), "ncalls",collections.Counter(len(L[r["sample_id"]]["calls"] or []) for r in F).most_common(5), "err",collections.Counter(str(L[r["sample_id"]]["features"].get("llm_error"))[:60] for r in F).most_common(4), "zero tok",sum((L[r["sample_id"]]["features"]["prompt_tokens"] or 0)==0 for r in F))
