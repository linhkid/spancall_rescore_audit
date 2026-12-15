import json, collections, pickle, numpy as np
B='/Users/linhnguyen/Documents/Work/Research/spancall_all/'; OUT=B+'rescore_audit/out/verify_selective/'
K=json.load(open(OUT+'blind_key.json')); L={int(k):v for k,v in json.load(open(OUT+'blind_labels.json')).items()}
rows=pickle.load(open(OUT+'rows.pkl','rb')); by={(r['corpus'],r['idx']):r for r in rows}
H={'gemma-nr':'google-gemma-4-26b-a4b-it-noreasoning','gptoss-r':'openai-gpt-oss-120b-reasoning','qwen-r':'qwen4-35b-a3b-reasoning'}
T=collections.defaultdict(collections.Counter); det=collections.defaultdict(list)
for k in K:
    l=L[k['n']]; sc=l['X'] if k['X']=='sc' else l['Y']; lm=l['X'] if k['X']=='llm' else l['Y']
    g=(k['group'],'SpanCall scored right, LLM scored wrong' if k['sc_right'] else 'LLM scored right, SpanCall scored wrong'); T[g][(sc,lm)]+=1; det[g].append((k['n'],sc,lm,k['enc'],k['llm']))
for g,c in sorted(T.items()):
    n=sum(c.values()); loser=1 if 'SpanCall scored right' in g[1] else 0
    print(g,'n',n,'| loser actually acceptable',sum(v for kk,v in c.items() if kk[loser]=='o'),'borderline',sum(v for kk,v in c.items() if kk[loser]=='b'),'not',sum(v for kk,v in c.items() if kk[loser]=='x'),
          '| winner acceptable',sum(v for kk,v in c.items() if kk[1-loser]=='o'),'borderline',sum(v for kk,v in c.items() if kk[1-loser]=='b'),'not',sum(v for kk,v in c.items() if kk[1-loser]=='x'),'| (sc,llm) table',dict(c))
    print('    ',det[g])
print('\nitems: n, group, gold, SpanCall, LLM')
for k in K:
    r=by[k['corpus'],k['idx']]; print(k['n'],k['group'],'SCright' if k['sc_right'] else 'LLMright','lab',L[k['n']],'X='+k['X'],'| gold',r['gold_tool'],json.dumps(r['gold_args'],ensure_ascii=False)[:230])
