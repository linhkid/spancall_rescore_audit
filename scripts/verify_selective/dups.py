import json, re, collections, pickle
B='/Users/linhnguyen/Documents/Work/Research/spancall_all/'
rd=lambda p:[json.loads(l) for l in open(p,encoding='utf-8')]
rows=pickle.load(open(B+'rescore_audit/out/verify_selective/rows.pkl','rb'))
TC=re.compile(r'<tool_call>\s*(.*?)\s*</tool_call>',re.S)
import ast
for corpus,sp in (('hermes','fair_hermes_eval'),('xlam','fair_xlam_eval')):
    ev=rd(B+f'rescore_audit/eval_v4/{sp}.jsonl'); R=[r for r in rows if r['corpus']==corpus]
    by=collections.defaultdict(list)
    for i,r in enumerate(ev): by[r['sample_id']].append(i)
    c=collections.Counter(); inclean=0
    for sid,v in by.items():
        if len(v)<2: continue
        a,b=ev[v[0]],ev[v[1]]
        d=[k for k in a if json.dumps(a[k],sort_keys=True)!=json.dumps(b[k],sort_keys=True)]
        tools_same_set=sorted(json.dumps(t,sort_keys=True) for t in a['tools'])==sorted(json.dumps(t,sort_keys=True) for t in b['tools'])
        ctx_same_set=sorted(json.dumps(t,sort_keys=True) for t in a['recent_context'])==sorted(json.dumps(t,sort_keys=True) for t in b['recent_context'])
        c[(tuple(k for k in d),('tools same set' if tools_same_set else 'TOOLS DIFFER'),('ctx same set' if ctx_same_set else 'CTX DIFFER'),(R[v[0]]['stratum'],R[v[1]]['stratum']),(R[v[0]]['kind'],R[v[1]]['kind']))]+=1
        for i in v:
            r=R[i]; 
            if (r['stratum']=='F' and r['kind']!='swap' and not r['leak']): inclean+=1
    print('##',sp); 
    for k,n in c.most_common(): print(n,k)
    print('dup rows inside clean F',inclean)
    # unparsable
    for i,r in enumerate(ev):
        for cx in r['recent_context']:
            if str(cx['key']).startswith('reply_'):
                for m in TC.finditer(str(cx['value'])):
                    s=m.group(1); ok=False
                    for f in (json.loads,ast.literal_eval):
                        try: f(s); ok=True; break
                        except Exception: pass
                    if not ok: print('UNPARSABLE row',i,r['sample_id'],R[i]['stratum'],R[i]['kind'],'leak already',R[i]['leak'],'\n   gold',json.dumps(r['ground_truth_calls'][0])[:300],'\n   text',s[:300])
                # truncated tool_call blocks (no closing tag)
                t=str(cx['value'])
                if '<tool_call>' in t and '</tool_call>' not in t: print('UNCLOSED row',i,R[i]['stratum'],R[i]['kind'],'leak',R[i]['leak'],t[:200])
