import sys, pickle, json, re, numpy as np, collections
B='/Users/linhnguyen/Documents/Work/Research/spancall_all/'; OUT=B+'rescore_audit/out/verify_selective/'
rows=pickle.load(open(OUT+'rows.pkl','rb')); R=json.load(open(OUT+'results_main.json')); SP=json.load(open(OUT+'results_split.json'))
L={'gemma-nr':'google-gemma-4-26b-a4b-it-noreasoning','gemma-r':'google-gemma-4-26b-a4b-it-reasoning','gptoss-low':'openai-gpt-oss-120b-low-reasoning','gptoss-r':'openai-gpt-oss-120b-reasoning','qwen-nr':'qwen4-35b-a3b-noreasoning','qwen-r':'qwen4-35b-a3b-reasoning'}
ev={c:[json.loads(l) for l in open(B+f'rescore_audit/eval_v4/fair_{c}_eval.jsonl')] for c in ('hermes','xlam')}
norm=lambda s:re.sub(r'\s+',' ',re.sub(r'\d[\d,.]*','#',s.lower())).strip()
cnt=collections.Counter((r['corpus'],r['sid']) for r in rows)
for r in rows: r['tmpl']=norm(ev[r['corpus']][r['idx']]['utterance']); r['dup']=cnt[r['corpus'],r['sid']]>1
F=lambda r:r['stratum']=='F' and r['kind']!='swap' and not r['leak']
A=lambda r:r['stratum']=='A' and r['kind']!='r7' and not r['leak']
Q={(c,s):[r for r in rows if r['corpus']==c and (F(r) or (s=='S2' and A(r)))] for c in('hermes','xlam') for s in('S1','S2')}
t=lambda e,th:(lambda r:r[e]['hit'] and not r[e]['pcx'] and r[e]['conf']>=th)
ag=lambda r:r['ub']['hit'] and r['mb']['hit'] and not r['ub']['pcx'] and r['ub']['tool']==r['mb']['tool'] and r['ub']['payload']==r['mb']['payload']
def bt(q,d,key,seed=3,nb=10000):
    u,inv=np.unique([r[key] for r in q],return_inverse=True); W=np.random.default_rng(seed).multinomial(len(u),np.full(len(u),1/len(u)),size=nb).astype(float)
    b=(W@np.bincount(inv,weights=d,minlength=len(u)))/(W@np.bincount(inv,minlength=len(u))); return np.percentile(b,[2.5,97.5])*100
dv=lambda q,e,a,g:np.array([(float(r[e]['com'])-float(r[L[a]]['com'])) if g(r) else 0. for r in q])
print('A. clean F (S1) with utterance-template clusters instead of source clusters; and without duplicate ids')
for c in('hermes','xlam'):
    for nm,e,g in (('ub .9','ub',t('ub',.9)),('mb .9','mb',t('mb',.9)),('agree','ub',ag)):
        q=Q[c,'S1']; z=[]
        for a in L:
            d=dv(q,e,a,g); s=bt(q,d,'src'); m=bt(q,d,'tmpl'); q2=[r for r in q if not r['dup']]; d2=dv(q2,e,a,g); z.append(f"{a} {100*d.mean():+.2f} src[{s[0]:+.1f},{s[1]:+.1f}] tmpl[{m[0]:+.1f},{m[1]:+.1f}] nodup {100*d2.mean():+.2f}")
        print(' ',c,nm,'|',' | '.join(z))
print('\nB. served rows only (SpanCall precision vs the same LLM on the same rows) at t=.9')
for s in('S1','S2'):
    for c in('hermes','xlam'):
        for k in('ub','mb'):
            z=[r for r in R['gate'] if (r['corpus'],r['rowset'],r['enc'],r['t'])==(c,s,k,.9)]
            print(f"  {s} {c} {k}: served {z[0]['n_commit']}/{z[0]['n']} SpanCall {100*z[0]['prec']:.1f}% vs LLM {100*min(r['llm_on_commit'] for r in z):.1f}-{100*max(r['llm_on_commit'] for r in z):.1f}% -> {100*min(r['prec']-r['llm_on_commit'] for r in z):+.1f}..{100*max(r['prec']-r['llm_on_commit'] for r in z):+.1f} pts on served rows; output-token saving {100*min(r['comp_save'] for r in z):.1f}-{100*max(r['comp_save'] for r in z):.1f}, prompt {100*min(r['prompt_save'] for r in z):.1f}-{100*max(r['prompt_save'] for r in z):.1f}")
print('\nC. stratum split of the .9 gate and break-even share of A rows for a 1-point loss')
for c in('hermes','xlam'):
    f=Q[c,'S1']; a_=[r for r in Q[c,'S2'] if A(r)]
    for nm,e,g in (('ub .9','ub',t('ub',.9)),('mb .9','mb',t('mb',.9)),('agree','ub',ag),('ub .99','ub',t('ub',.99)),('mb .99','mb',t('mb',.99))):
        df=np.array([dv(f,e,a,g).mean() for a in L])*100; da=np.array([dv(a_,e,a,g).mean() for a in L])*100
        be=[(x+1)/(x-y) if x>-1 and x!=y else 0 for x,y in zip(df,da)]
        print(f"  {c} {nm}: F rows {df.min():+.2f}..{df.max():+.2f} (mean {df.mean():+.2f}); A rows {da.min():+.2f}..{da.max():+.2f} (mean {da.mean():+.2f}); A share in this set {100*len(a_)/(len(a_)+len(f)):.0f}%; A share at which loss reaches 1 pt, mean over LLMs {(df.mean()+1)/(df.mean()-da.mean())*100:.0f}%")
print('\nD. split-half summary over the six LLMs (grid of 8 thresholds)')
for s in('S1','S2'):
    for c in('hermes','xlam'):
        for k in('ub','mb'):
            z=[r for r in SP['split'] if (r['grid'],r['rowset'],r['corpus'],r['enc'])==('grid8',s,c,k)]
            f=lambda v:f'{100*v:+.2f}'
            print(f"  {s} {c} {k}: test diff (mean over splits) {f(min(r['diff']['mean'] for r in z))}..{f(max(r['diff']['mean'] for r in z))}, 2.5th pct {f(min(r['diff']['p2_5'] for r in z))}..{f(max(r['diff']['p2_5'] for r in z))}, 97.5th {f(min(r['diff']['p97_5'] for r in z))}..{f(max(r['diff']['p97_5'] for r in z))}; misses own 1-pt rule {100*min(r['miss1'] for r in z):.0f}-{100*max(r['miss1'] for r in z):.0f}% (mean {100*np.mean([r['miss1'] for r in z]):.0f}%), >2pt {100*np.mean([r['miss2'] for r in z]):.0f}%; saving {100*min(r['save']['mean'] for r in z):.0f}-{100*max(r['save']['mean'] for r in z):.0f}% ; t=.9 chosen {100*np.mean([r['chosen'].get('0.9',0)/200 for r in z]):.0f}% of splits, nothing qualifies {100*np.mean([r['chosen'].get('LLM-all',0)/200 for r in z]):.0f}%; fixed .9 on same halves {f(min(r['fixed09']['diff']['mean'] for r in z))}..{f(max(r['fixed09']['diff']['mean'] for r in z))}, miss {100*np.mean([r['fixed09']['miss1'] for r in z]):.0f}%; optimism {f(np.mean([r['optimism'] for r in z]))}")
print('\nE. cross-corpus summary (grid of 8)')
for s in('S1','S2'):
    for a in('hermes','xlam'):
        z=[r for r in SP['cross'] if r['grid']=='grid8' and r['rowset']==s and r['choose']==a]; act=[r for r in z if r['t']!='LLM-all']
        print(f"  {s} choose on {a}: t {dict(collections.Counter(r['t'] for r in z))}; test diff {100*min(r['diff'] for r in act):+.2f}..{100*max(r['diff'] for r in act):+.2f}; intervals below 0: {sum(r['ci'][1]<0 for r in act)}/{len(z)}, above 0: {sum(r['ci'][0]>0 for r in act)}/{len(z)}; worse than -1pt {sum(r['diff']<-.01 for r in z)}/{len(z)}; saving {100*min(r['save'] for r in z):.0f}-{100*max(r['save'] for r in z):.0f}%")
print('\nF. thresholds .95/.98/.99 on S2: range and intervals below 0')
for c in('hermes','xlam'):
    for k in('ub','mb'):
        print(f"  {c} {k}: "+' | '.join(f"t={th}: {100*min(r['diff'] for r in z):+.2f}..{100*max(r['diff'] for r in z):+.2f} below0 {sum(r['ci'][1]<0 for r in z)}/6 save {100*min(r['tok_save'] for r in z):.0f}-{100*max(r['tok_save'] for r in z):.0f}%" for th in(.9,.95,.98,.99) for z in [[r for r in R['gate'] if (r['corpus'],r['rowset'],r['enc'],r['t'])==(c,'S2',k,th)]]))
print('\nG. non-inferiority view at t=.9: lower 95% end vs a 1-point margin (S1)')
for c in('hermes','xlam'):
    for k in('ub','mb'):
        z=[r for r in R['gate'] if (r['corpus'],r['rowset'],r['enc'],r['t'])==(c,'S1',k,.9)]; print(f"  {c} {k}: lower ends {100*min(r['ci'][0] for r in z):+.2f}..{100*max(r['ci'][0] for r in z):+.2f}; within 1 pt shown for {sum(r['ci'][0]>-.01 for r in z)}/6 LLMs")
print('\nH. exact-match bias from my 64 blind-labelled clean-F rows (borderline = half)')
K=json.load(open(OUT+'blind_key.json')); Lb={int(k):v for k,v in json.load(open(OUT+'blind_labels.json')).items()}; val={'o':1,'b':.5,'x':0}
fac={}
for c,g in(('hermes','hermes-F'),('xlam','xlam-F')):
    w=[(1-val[Lb[k['n']]['X' if k['X']=='llm' else 'Y']])-(1-val[Lb[k['n']]['X' if k['X']=='sc' else 'Y']]) for k in K if k['group']==g and k['sc_right']]
    l=[(1-val[Lb[k['n']]['X' if k['X']=='sc' else 'Y']])-(1-val[Lb[k['n']]['X' if k['X']=='llm' else 'Y']]) for k in K if k['group']==g and not k['sc_right']]
    fac[c]=(np.array(w),np.array(l)); print(f"  {c}: a scored win is worth {np.mean(w):.2f} real wins (n={len(w)}), a scored loss {np.mean(l):.2f} real losses (n={len(l)})")
rng=np.random.default_rng(8)
for c in('hermes','xlam'):
    for k in('ub','mb'):
        for a in('gemma-nr','gptoss-r','qwen-r'):
            r=next(x for x in R['gate'] if (x['corpus'],x['rowset'],x['enc'],x['t'],x['llm'])==(c,'S1',k,.9,a)); w,l=fac[c]
            est=(r['win']*w.mean()-r['loss']*l.mean())/r['n']; bs=[(r['win']*rng.choice(w,len(w)).mean()-r['loss']*rng.choice(l,len(l)).mean())/r['n'] for _ in range(4000)]
            print(f"    {c} {k} {a}: scored {100*r['diff']:+.2f} (w{r['win']}/l{r['loss']}) -> reading-adjusted {100*est:+.2f} [{100*np.percentile(bs,2.5):+.2f},{100*np.percentile(bs,97.5):+.2f}] (label sampling only)")
