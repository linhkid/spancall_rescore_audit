import pickle, json, collections, re, numpy as np
B='/Users/linhnguyen/Documents/Work/Research/spancall_all/'; OUT=B+'rescore_audit/out/verify_selective/'
rows=pickle.load(open(OUT+'rows.pkl','rb'))
L={'gemma-nr':'google-gemma-4-26b-a4b-it-noreasoning','gemma-r':'google-gemma-4-26b-a4b-it-reasoning','gptoss-low':'openai-gpt-oss-120b-low-reasoning','gptoss-r':'openai-gpt-oss-120b-reasoning','qwen-nr':'qwen4-35b-a3b-noreasoning','qwen-r':'qwen4-35b-a3b-reasoning'}
ev={c:[json.loads(l) for l in open(B+f'rescore_audit/eval_v4/fair_{c}_eval.jsonl')] for c in ('hermes','xlam')}
norm=lambda s:re.sub(r'\s+',' ',re.sub(r'\d[\d,.]*','#',s.lower())).strip()
for r in rows: r['tmpl']=norm(ev[r['corpus']][r['idx']]['utterance']); r['utt']=ev[r['corpus']][r['idx']]['utterance']
strq=lambda a,b:isinstance(a,dict) and isinstance(b,dict) and set(a)==set(b) and all(str(a[k])==str(b[k]) for k in a)
F=lambda r:r['stratum']=='F' and r['kind']!='swap' and not r['leak']
A=lambda r:r['stratum']=='A' and r['kind']!='r7' and not r['leak']
com=lambda r,k,t:r[k]['hit'] and not r[k]['pcx'] and r[k]['conf']>=t
agr=lambda r:r['ub']['hit'] and r['mb']['hit'] and not r['ub']['pcx'] and r['ub']['tool']==r['mb']['tool'] and strq(r['ub']['payload'],r['mb']['payload'])
iscur=lambda r:r['gold_tool'] in('convert_currency',) 
sets={(c,s):[r for r in rows if r['corpus']==c and (F(r) or (s=='S2' and A(r)))] for c in('hermes','xlam') for s in('S1','S2')}
for (c,s),Q in sets.items():
    t=collections.Counter(r['tmpl'] for r in Q)
    print(f'{c} {s} rows {len(Q)} sources {len({r["src"] for r in Q})} distinct number-normalised utterances {len(t)}; most repeated:',[(n,k[:90]) for k,n in t.most_common(4)])
print()
for c in('hermes','xlam'):
    Q=[r for r in rows if r['corpus']==c and r['gold_tool']=='convert_currency']
    print(c,'convert_currency rows by set:',collections.Counter(('F-clean' if F(r) else 'A-used' if A(r) else 'excluded:'+r['stratum']+'/'+r['kind']+('/leak' if r['leak'] else '')) for r in Q))
Q=[r for r in rows if r['corpus']=='hermes' and A(r) and r['gold_tool']=='convert_currency']
print('Hermes A convert_currency templates',collections.Counter(r['tmpl'] for r in Q).most_common(8))
def rev(p,g):
    ks=[k for k in g if k.startswith('from')]+[k for k in g if k.startswith('to')]
    return p
for k in('ub','mb'):
    h=[r for r in Q if r[k]['hit']]
    # reversed = the 'from' slot holds Euro wording and the 'to' slot dollar wording while gold is USD->EUR
    def isrev(r):
        p=r[k]['payload'] or {}; f=next((str(v) for a,v in p.items() if a.startswith('from')),''); t=next((str(v) for a,v in p.items() if a.startswith('to')),'')
        g=r['gold_args']; gf=next((str(v) for a,v in g.items() if a.startswith('from')),''); gt=next((str(v) for a,v in g.items() if a.startswith('to')),'')
        cur=lambda x:'EUR' if 'eur' in x.lower() else 'USD' if ('dollar' in x.lower() or 'usd' in x.lower()) else x
        return cur(f)==cur(gt) and cur(t)==cur(gf) and cur(f)!=cur(t)
    print(k,'on these',len(Q),'rows: hit',len(h),'reversed direction',sum(isrev(r) for r in h),'conf min/med/max',np.round(np.percentile([r[k]['conf'] for r in h],[0,50,100]),4) if h else None,'commit t=.9',sum(com(r,k,.9) for r in Q),'t=.95',sum(com(r,k,.95) for r in Q),'t=.98',sum(com(r,k,.98) for r in Q),'agree',sum(agr(r) for r in Q))
    print('   distinct payload examples',collections.Counter(json.dumps({a:b for a,b in (r[k]['payload'] or {}).items() if a!='amount'},sort_keys=True) for r in h).most_common(4))
# --- effect on S2 diffs ---
TS=[0,.5,.7,.8,.9,.95,.98,.99]
def diffs(Q,commit,e,s): return np.array([(float(r[e]['com'])-float(r[s]['com'])) if commit(r) else 0. for r in Q])
def boot(Q,d,key,nb=10000,seed=5,w=None):
    u,inv=np.unique([r[key] for r in Q],return_inverse=True); W=np.random.default_rng(seed).multinomial(len(u),np.full(len(u),1/len(u)),size=nb).astype(float)
    w=np.ones(len(Q)) if w is None else w
    b=(W@np.bincount(inv,weights=d*w,minlength=len(u)))/(W@np.bincount(inv,weights=w,minlength=len(u))); return (d*w).sum()/w.sum(),np.percentile(b,[2.5,97.5]),len(u)
out=[]
print('\nS2 differences vs LLM-only: as prescribed (cluster=source) | cluster=utterance template | one vote per template | without the currency template')
for c in('hermes','xlam'):
    Q=sets[c,'S2']; tc=collections.Counter(r['tmpl'] for r in Q); top=tc.most_common(1)[0][0] if c=='hermes' else None
    w=np.array([1/tc[r['tmpl']] for r in Q])
    for g in [('ub',.9),('mb',.9),('ub',.95),('mb',.95),('ub',.98),('mb',.98),('agree',None)]:
        e='ub' if g[0]=='agree' else g[0]; cf=agr if g[0]=='agree' else (lambda r,g=g:com(r,g[0],g[1]))
        line=f'{c} {g}: '
        for a,s in L.items():
            d=diffs(Q,cf,e,s); m,ci,n=boot(Q,d,'src'); m2,ci2,n2=boot(Q,d,'tmpl'); m3,ci3,_=boot(Q,d,'tmpl',w=w)
            keep=np.array([not(r['gold_tool']=='convert_currency' and r['stratum']=='A') for r in Q]); Q4=[r for r,k in zip(Q,keep) if k]; m4,ci4,_=boot(Q4,d[keep],'src')
            out.append(dict(corpus=c,gate=list(g),llm=a,prescribed=[m,*ci],tmpl_cluster=[m2,*ci2],one_per_tmpl=[m3,*ci3],no_currency=[m4,*ci4],n_src=n,n_tmpl=n2,n_nocur=len(Q4)))
            line+=f'{a} {100*m:+.2f}[{100*ci[0]:+.1f},{100*ci[1]:+.1f}] | {100*ci2[0]:+.1f},{100*ci2[1]:+.1f} | {100*m3:+.2f}[{100*ci3[0]:+.1f},{100*ci3[1]:+.1f}] | {100*m4:+.2f}[{100*ci4[0]:+.1f},{100*ci4[1]:+.1f}] ;; '
        print(line)
json.dump(out,open(OUT+'results_template.json','w'),indent=1)
