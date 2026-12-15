"""Parts 1-3: gated Router+Schema, agreement gate, plain Router. Own code. Saves everything before any claims file is read."""
import pickle, json, numpy as np, collections, csv
B='/Users/linhnguyen/Documents/Work/Research/spancall_all/'; OUT=B+'rescore_audit/out/verify_selective/'
rows=pickle.load(open(OUT+'rows.pkl','rb'))
LLMS=['google-gemma-4-26b-a4b-it-noreasoning','google-gemma-4-26b-a4b-it-reasoning','openai-gpt-oss-120b-low-reasoning','openai-gpt-oss-120b-reasoning','qwen4-35b-a3b-noreasoning','qwen4-35b-a3b-reasoning']
SH={'google-gemma-4-26b-a4b-it-noreasoning':'gemma-nr','google-gemma-4-26b-a4b-it-reasoning':'gemma-r','openai-gpt-oss-120b-low-reasoning':'gptoss-low','openai-gpt-oss-120b-reasoning':'gptoss-r','qwen4-35b-a3b-noreasoning':'qwen-nr','qwen4-35b-a3b-reasoning':'qwen-r'}
TS=[0,0.5,0.7,0.8,0.9,0.95,0.98,0.99]
NB=10000
strq=lambda a,b:isinstance(a,dict) and isinstance(b,dict) and set(a)==set(b) and all(str(a[k])==str(b[k]) for k in a)
jsq=lambda a,b:json.dumps(a,sort_keys=True,ensure_ascii=False)==json.dumps(b,sort_keys=True,ensure_ascii=False)

def sel(corpus,rs):
    Q=[r for r in rows if r['corpus']==corpus and r['stratum']=='F' and r['kind']!='swap' and not r['leak']]
    if rs=='S2': Q=Q+[r for r in rows if r['corpus']==corpus and r['stratum']=='A' and r['kind']!='r7' and not r['leak']]
    return Q
D={}
for c in ('hermes','xlam'):
    for rs in ('S1','S2'):
        Q=sel(c,rs); d=dict(n=len(Q),src=[r['src'] for r in Q],Q=Q)
        u,inv=np.unique(d['src'],return_inverse=True); d['inv']=inv; d['C']=len(u)
        for k in ('ub','mb'):
            d[k]={f:np.array([r[k][f] for r in Q]) for f in ('hit','conf','com','off','pcx')}
        d['agree_str']=np.array([r['ub']['hit'] and r['mb']['hit'] and r['ub']['tool']==r['mb']['tool'] and strq(r['ub']['payload'],r['mb']['payload']) for r in Q])
        d['agree_json']=np.array([r['ub']['hit'] and r['mb']['hit'] and r['ub']['tool']==r['mb']['tool'] and jsq(r['ub']['payload'],r['mb']['payload']) for r in Q])
        for s in LLMS: d[s]=dict(com=np.array([r[s]['com'] for r in Q]),tok=np.array([r[s]['pt']+r[s]['ct'] for r in Q],float),pt=np.array([r[s]['pt'] for r in Q],float),ct=np.array([r[s]['ct'] for r in Q],float))
        rng=np.random.default_rng(20261215+(c=='xlam')*7+(rs=='S2')*13)
        d['W']=rng.multinomial(d['C'],np.full(d['C'],1/d['C']),size=NB).astype(np.float64)   # resampled source counts
        D[c,rs]=d
def agg(d,x): return np.bincount(d['inv'],weights=np.asarray(x,float),minlength=d['C'])
def boot(d,x):  # ratio mean of x per row
    nc=agg(d,np.ones(d['n'])); return (d['W']@agg(d,x))/(d['W']@nc)
def ci(b): return [float(np.percentile(b,2.5)),float(np.percentile(b,97.5))]
def evalgate(d,commit,acc_enc,s):
    L=d[s]; a=np.where(commit,acc_enc,L['com']).astype(float); l=L['com'].astype(float); diff=a-l
    b=boot(d,diff)
    res=dict(n=d['n'],n_commit=int(commit.sum()),cover=float(commit.mean()),llm_share=float((~commit).mean()),
        llm_acc=float(l.mean()),acc=float(a.mean()),diff=float(diff.mean()),ci=ci(b),
        tok_save=float(1-L['tok'][~commit].sum()/L['tok'].sum()),prompt_save=float(1-L['pt'][~commit].sum()/L['pt'].sum()),comp_save=float(1-L['ct'][~commit].sum()/L['ct'].sum()),
        prec=float(acc_enc[commit].mean()) if commit.any() else None, llm_on_commit=float(L['com'][commit].mean()) if commit.any() else None,
        win=int((commit&acc_enc&~L['com']).sum()),loss=int((commit&~acc_enc&L['com']).sum()),both_wrong=int((commit&~acc_enc&~L['com']).sum()))
    return res,b
R={'gate':[], 'agree':[], 'router':[], 'llm_only':[]}; BB={}
for (c,rs),d in D.items():
    for s in LLMS:
        R['llm_only'].append(dict(corpus=c,rowset=rs,llm=SH[s],n=d['n'],sources=d['C'],acc=float(d[s]['com'].mean()),tok=float(d[s]['tok'].mean())))
    for k in ('ub','mb'):
        e=d[k]
        for s in LLMS:
            for t in TS:
                commit=e['hit']&~e['pcx']&(e['conf']>=t)
                r,b=evalgate(d,commit,e['com'],s); r.update(corpus=c,rowset=rs,enc=k,llm=SH[s],t=t); R['gate'].append(r); BB['gate',c,rs,k,s,t]=b
            r,b=evalgate(d,e['hit'],e['com'],s); r.update(corpus=c,rowset=rs,enc=k,llm=SH[s]); R['router'].append(r); BB['router',c,rs,k,s]=b
    for nm in ('agree_str','agree_json'):
        for s in LLMS:
            commit=d[nm]&~d['ub']['pcx']
            assert (d['ub']['com'][d[nm]]==d['ub']['off'][d[nm]]).all()
            r,b=evalgate(d,commit,d['ub']['com'],s); r.update(corpus=c,rowset=rs,eq=nm,llm=SH[s],cov_hit_both=float((d['ub']['hit']&d['mb']['hit']).mean())); R['agree'].append(r); BB[nm,c,rs,s]=b
# macro
M=[]
for rs in ('S1','S2'):
    for k in ('ub','mb'):
        for s in LLMS:
            for t in TS:
                h,x=[next(r for r in R['gate'] if (r['corpus'],r['rowset'],r['enc'],r['llm'],r['t'])==(c,rs,k,SH[s],t)) for c in ('hermes','xlam')]
                b=(BB['gate','hermes',rs,k,s,t]+BB['gate','xlam',rs,k,s,t])/2
                M.append(dict(kind='gate',rowset=rs,enc=k,llm=SH[s],t=t,diff=(h['diff']+x['diff'])/2,ci=ci(b),llm_share=(h['llm_share']+x['llm_share'])/2,tok_save=(h['tok_save']+x['tok_save'])/2))
            h,x=[next(r for r in R['router'] if (r['corpus'],r['rowset'],r['enc'],r['llm'])==(c,rs,k,SH[s])) for c in ('hermes','xlam')]
            b=(BB['router','hermes',rs,k,s]+BB['router','xlam',rs,k,s])/2
            M.append(dict(kind='router',rowset=rs,enc=k,llm=SH[s],diff=(h['diff']+x['diff'])/2,ci=ci(b),llm_share=(h['llm_share']+x['llm_share'])/2,tok_save=(h['tok_save']+x['tok_save'])/2))
    for nm in ('agree_str','agree_json'):
        for s in LLMS:
            h,x=[next(r for r in R['agree'] if (r['corpus'],r['rowset'],r['eq'],r['llm'])==(c,rs,nm,SH[s])) for c in ('hermes','xlam')]
            b=(BB[nm,'hermes',rs,s]+BB[nm,'xlam',rs,s])/2
            M.append(dict(kind=nm,rowset=rs,llm=SH[s],diff=(h['diff']+x['diff'])/2,ci=ci(b),llm_share=(h['llm_share']+x['llm_share'])/2,tok_save=(h['tok_save']+x['tok_save'])/2))
R['macro']=M
json.dump(R,open(OUT+'results_main.json','w'),indent=1)
p=lambda v:f'{100*v:+.2f}'; q=lambda v:'   -  ' if v is None else f'{100*v:.1f}'
for rs in ('S1','S2'):
    for c in ('hermes','xlam'):
        print(f'\n=== {c} {rs} n={D[c,rs]["n"]} sources={D[c,rs]["C"]}')
        print('LLM-only:',{r['llm']:round(100*r['acc'],2) for r in R['llm_only'] if r['corpus']==c and r['rowset']==rs})
        for k in ('ub','mb'):
            for t in TS:
                L=[r for r in R['gate'] if r['corpus']==c and r['rowset']==rs and r['enc']==k and r['t']==t]
                z=L[0]
                print(f" {k} t={t:<4} cover {q(z['cover'])} LLMshare {q(z['llm_share'])} prec {q(z['prec'])} | "+' | '.join(f"{r['llm']} {p(r['diff'])} [{p(r['ci'][0])},{p(r['ci'][1])}] sv{q(r['tok_save'])}" for r in L))
            L=[r for r in R['router'] if r['corpus']==c and r['rowset']==rs and r['enc']==k]; z=L[0]
            print(f" {k} ROUTER cover {q(z['cover'])} prec {q(z['prec'])} | "+' | '.join(f"{r['llm']} {p(r['diff'])} [{p(r['ci'][0])},{p(r['ci'][1])}] sv{q(r['tok_save'])}" for r in L))
        for nm in ('agree_str','agree_json'):
            L=[r for r in R['agree'] if r['corpus']==c and r['rowset']==rs and r['eq']==nm]; z=L[0]
            print(f" {nm} cover {q(z['cover'])} n {z['n_commit']} prec {q(z['prec'])} | "+' | '.join(f"{r['llm']} {p(r['diff'])} [{p(r['ci'][0])},{p(r['ci'][1])}] sv{q(r['tok_save'])} llm@c {q(r['llm_on_commit'])} w{r['win']}/l{r['loss']}" for r in L))
print('\nMACRO')
for m in M:
    if m['kind']=='gate' and m['t'] not in (0,0.9): continue
    print(m['kind'],m['rowset'],m.get('enc',''),m.get('t',''),m['llm'],p(m['diff']),[p(v) for v in m['ci']],'share',q(m['llm_share']),'save',q(m['tok_save']))
