"""Attack: is t=0.9 an artefact of choosing on the test rows? Split-half (200x) by source example, and cross-corpus."""
import pickle, json, numpy as np
B='/Users/linhnguyen/Documents/Work/Research/spancall_all/'; OUT=B+'rescore_audit/out/verify_selective/'
rows=pickle.load(open(OUT+'rows.pkl','rb'))
LLMS=['google-gemma-4-26b-a4b-it-noreasoning','google-gemma-4-26b-a4b-it-reasoning','openai-gpt-oss-120b-low-reasoning','openai-gpt-oss-120b-reasoning','qwen4-35b-a3b-noreasoning','qwen4-35b-a3b-reasoning']
SH=['gemma-nr','gemma-r','gptoss-low','gptoss-r','qwen-nr','qwen-r']
GRID=[0,0.5,0.7,0.8,0.9,0.95,0.98,0.99]; FINE=[0]+[round(.05*i,2) for i in range(1,20)]+[.96,.97,.98,.985,.99,.995,.999]
NS=200; MARG=0.01
def sel(corpus,rs):
    Q=[r for r in rows if r['corpus']==corpus and r['stratum']=='F' and r['kind']!='swap' and not r['leak']]
    if rs=='S2': Q=Q+[r for r in rows if r['corpus']==corpus and r['stratum']=='A' and r['kind']!='r7' and not r['leak']]
    return Q
def arrays(Q,k,s,grid):
    """per row: diff and routed tokens for each threshold (last column = LLM answers everything)"""
    e=[r[k] for r in Q]; hit=np.array([x['hit'] and not x['pcx'] for x in e]); conf=np.array([x['conf'] for x in e]); com=np.array([x['com'] for x in e],float)
    l=np.array([r[s]['com'] for r in Q],float); tok=np.array([r[s]['pt']+r[s]['ct'] for r in Q],float)
    T=np.array(list(grid)+[np.inf]); C=hit[:,None]&(conf[:,None]>=T[None,:])
    return np.where(C,(com-l)[:,None],0.0), np.where(C,tok[:,None],0.0), tok, C, com, l
def choose(dm): # dm = mean diff per threshold on the choosing half; lowest threshold within the margin, else LLM for all
    ok=np.where(dm[:-1]>=-MARG-1e-12)[0]; return int(ok[0]) if len(ok) else len(dm)-1
def halves(Q,rng):
    u,inv=np.unique([r['src'] for r in Q],return_inverse=True); p=rng.permutation(len(u)); m=np.zeros(len(u),bool); m[p[:len(u)//2]]=True
    return m[inv]
pc=lambda a,q:float(np.percentile(a,q))
summ=lambda a:dict(mean=float(np.mean(a)),median=pc(a,50),p2_5=pc(a,2.5),p10=pc(a,10),p90=pc(a,90),p97_5=pc(a,97.5))
res={'split':[], 'cross':[], 'pooled_llm':[], 'pooled_all':[]}
for gname,grid in (('grid8',GRID),('fine',FINE)):
    i9=grid.index(0.9)
    for rs in ('S1','S2'):
        for c in ('hermes','xlam'):
            Q=sel(c,rs); rng=np.random.default_rng(4242); H=[halves(Q,rng) for _ in range(NS)]
            for k in ('ub','mb'):
                allD=[]; allT=[]; toks=[]
                for s,sh in zip(LLMS,SH):
                    Df,Tk,tok,_,_,_=arrays(Q,k,s,grid); allD.append(Df); allT.append(Tk); toks.append(tok)
                    td=[];sv=[];dd=[];ts=[];d9=[];s9=[]
                    for m in H:
                        j=choose(Df[m].mean(0)); te=~m
                        td.append(Df[te,j].mean()); sv.append(Tk[te,j].sum()/tok[te].sum()); dd.append(Df[m,j].mean()); ts.append(j)
                        d9.append(Df[te,i9].mean()); s9.append(Tk[te,i9].sum()/tok[te].sum())
                    td,sv,dd=map(np.array,(td,sv,dd)); lab=list(map(str,grid))+['LLM-all']
                    res['split'].append(dict(grid=gname,rowset=rs,corpus=c,enc=k,llm=sh,diff=summ(td),save=summ(sv),dev_diff=float(dd.mean()),optimism=float((dd-td).mean()),
                        miss1=float((td<-0.01-1e-12).mean()),miss2=float((td<-0.02-1e-12).mean()),neg=float((td<-1e-12).mean()),chosen={lab[j]:int(ts.count(j)) for j in sorted(set(ts))},
                        fixed09=dict(diff=summ(d9),miss1=float((np.array(d9)<-0.01-1e-12).mean()),save=float(np.mean(s9)))))
                # one threshold for all six LLMs: every LLM must be within the margin (strict) / on average
                for rule in ('mean','worst'):
                    td=[];sv=[];ts=[];w=[]
                    for m in H:
                        dm=np.array([Df[m].mean(0) for Df in allD]); z=dm.mean(0) if rule=='mean' else dm.min(0)
                        j=choose(z); te=~m; v=np.array([Df[te,j].mean() for Df in allD]); td.append(v.mean()); w.append(v.min()); sv.append(np.mean([Tk[te,j].sum()/t[te].sum() for Tk,t in zip(allT,toks)])); ts.append(j)
                    res['pooled_llm'].append(dict(grid=gname,rowset=rs,corpus=c,enc=k,rule=rule,diff=summ(td),worst=summ(w),save=summ(sv),miss1=float((np.array(td)<-0.01-1e-12).mean()),miss1_worst=float((np.array(w)<-0.01-1e-12).mean()),chosen={lab[j]:int(ts.count(j)) for j in sorted(set(ts))}))
        # cross corpus
        for k in ('ub','mb'):
            for s,sh in zip(LLMS,SH):
                A={c:arrays(sel(c,rs),k,s,grid) for c in ('hermes','xlam')}
                for a,b in (('hermes','xlam'),('xlam','hermes')):
                    j=choose(A[a][0].mean(0)); Df,Tk,tok=A[b][:3]; lab=list(map(str,grid))+['LLM-all']
                    Q=sel(b,rs); u,inv=np.unique([r['src'] for r in Q],return_inverse=True); W=np.random.default_rng(99).multinomial(len(u),np.full(len(u),1/len(u)),size=10000).astype(float)
                    num=W@np.bincount(inv,weights=Df[:,j],minlength=len(u)); den=W@np.bincount(inv,minlength=len(u)).astype(float); bb=num/den
                    res['cross'].append(dict(grid=gname,rowset=rs,enc=k,llm=sh,choose=a,test=b,t=lab[j],dev_diff=float(A[a][0][:,j].mean()),diff=float(Df[:,j].mean()),ci=[pc(bb,2.5),pc(bb,97.5)],save=float(Tk[:,j].sum()/tok.sum())))
json.dump(res,open(OUT+'results_split.json','w'),indent=1)
p=lambda v:f'{100*v:+.2f}'
for g in ('grid8','fine'):
    print('\n######## SPLIT-HALF',g,'(test half; 200 splits)')
    for r in res['split']:
        if r['grid']!=g: continue
        d=r['diff'];s=r['save']
        print(f"{r['rowset']} {r['corpus']:6s} {r['enc']} {r['llm']:10s} test diff mean {p(d['mean'])} med {p(d['median'])} [{p(d['p2_5'])},{p(d['p97_5'])}] miss>1pt {r['miss1']:.2f} >2pt {r['miss2']:.2f} | save mean {100*s['mean']:.1f} [{100*s['p2_5']:.1f},{100*s['p97_5']:.1f}] | dev {p(r['dev_diff'])} optimism {p(r['optimism'])} | fixed .9: {p(r['fixed09']['diff']['mean'])} miss {r['fixed09']['miss1']:.2f} | {r['chosen']}")
print('\n######## CROSS-CORPUS')
for r in res['cross']:
    print(f"{r['grid']:5s} {r['rowset']} {r['enc']} {r['llm']:10s} choose {r['choose']:6s}-> t={r['t']:7s} (dev {p(r['dev_diff'])}) test {r['test']:6s} {p(r['diff'])} [{p(r['ci'][0])},{p(r['ci'][1])}] save {100*r['save']:.1f}")
print('\n######## one threshold for all six LLMs')
for r in res['pooled_llm']: print(r['grid'],r['rowset'],r['corpus'],r['enc'],r['rule'],'mean diff',p(r['diff']['mean']),[p(r['diff']['p2_5']),p(r['diff']['p97_5'])],'miss',r['miss1'],'worst LLM',p(r['worst']['mean']),'miss worst',r['miss1_worst'],'save',round(100*r['save']['mean'],1),r['chosen'])
