import json, pickle, numpy as np
B='/Users/linhnguyen/Documents/Work/Research/spancall_all/'; OUT=B+'rescore_audit/out/verify_selective/'
T=json.load(open(OUT+'results_template.json')); R=json.load(open(OUT+'results_main.json'))
print('currency-template sensitivity on the larger set: range, intervals entirely below 0')
for c in('hermes','xlam'):
    for g in(['ub',.9],['mb',.9],['ub',.98],['mb',.98],['agree',None]):
        z=[t for t in T if t['corpus']==c and t['gate']==g]; s=lambda k:f"{100*min(t[k][0] for t in z):+.2f}..{100*max(t[k][0] for t in z):+.2f} below0 {sum(t[k][2]<0 for t in z)}/6"
        print(' ',c,g,'| by source',s('prescribed'),'| by request text',s('tmpl_cluster'),'| one vote per text',s('one_per_tmpl'),'| without 40 currency rows',s('no_currency'),'n',z[0]['n_nocur'])
rows=pickle.load(open(OUT+'rows.pkl','rb')); LL=['google-gemma-4-26b-a4b-it-noreasoning','google-gemma-4-26b-a4b-it-reasoning','openai-gpt-oss-120b-low-reasoning','openai-gpt-oss-120b-reasoning','qwen4-35b-a3b-noreasoning','qwen4-35b-a3b-reasoning']
F=lambda r:r['stratum']=='F' and r['kind']!='swap' and not r['leak']; A=lambda r:r['stratum']=='A' and r['kind']!='r7' and not r['leak']
print('reweighting the larger set to the A share of the full split (Hermes 46.7%, xLAM 32.9%)')
for c,w in(('hermes',.467),('xlam',.329)):
    for e in('ub','mb'):
        for th in(.9,.99):
            f=[r for r in rows if r['corpus']==c and F(r)]; a=[r for r in rows if r['corpus']==c and A(r)]
            d=lambda q,s:np.mean([(r[e]['com']-r[s]['com']) if (r[e]['hit'] and not r[e]['pcx'] and r[e]['conf']>=th) else 0. for r in q])
            v=[100*((1-w)*d(f,s)+w*d(a,s)) for s in LL]; print(f"  {c} {e} t={th}: {min(v):+.2f}..{max(v):+.2f}  worse than -1 pt for {sum(x<-1 for x in v)}/6")
print('macro at t=.9 and agreement gate:'); 
for rs in('S1','S2'):
    for e in('ub','mb'):
        z=[m for m in R['macro'] if m['kind']=='gate' and m['rowset']==rs and m['enc']==e and m['t']==.9]; print(f"  {rs} {e}: {100*min(m['diff'] for m in z):+.2f}..{100*max(m['diff'] for m in z):+.2f} below0 {sum(m['ci'][1]<0 for m in z)}/6 above0 {sum(m['ci'][0]>0 for m in z)}/6 save {100*min(m['tok_save'] for m in z):.0f}-{100*max(m['tok_save'] for m in z):.0f}")
    z=[m for m in R['macro'] if m['kind']=='agree_str' and m['rowset']==rs]; print(f"  {rs} agree: {100*min(m['diff'] for m in z):+.2f}..{100*max(m['diff'] for m in z):+.2f} below0 {sum(m['ci'][1]<0 for m in z)}/6 above0 {sum(m['ci'][0]>0 for m in z)}/6 save {100*min(m['tok_save'] for m in z):.0f}-{100*max(m['tok_save'] for m in z):.0f}")
print('ungated Router+Schema (t=0), S1 and S2'); 
for rs in('S1','S2'):
    for c in('hermes','xlam'):
        for e in('ub','mb'):
            z=[r for r in R['gate'] if (r['corpus'],r['rowset'],r['enc'],r['t'])==(c,rs,e,0)]; print(f"  {rs} {c} {e}: {100*min(r['diff'] for r in z):+.2f}..{100*max(r['diff'] for r in z):+.2f} below0 {sum(r['ci'][1]<0 for r in z)}/6 above0 {sum(r['ci'][0]>0 for r in z)}/6")
print('how many LLMs are within 1 pt (point estimate) at t=.9 on S1:',{(c,e):sum(r['diff']>=-.01 for r in R['gate'] if (r['corpus'],r['rowset'],r['enc'],r['t'])==(c,'S1',e,.9)) for c in('hermes','xlam') for e in('ub','mb')})
