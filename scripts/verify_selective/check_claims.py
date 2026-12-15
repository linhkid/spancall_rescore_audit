import sys, pickle, json, numpy as np, collections
B='/Users/linhnguyen/Documents/Work/Research/spancall_all/'; OUT=B+'rescore_audit/out/verify_selective/'
sys.path.insert(0,B+'spancall')
from spancall.eval.toolcall.evaluator import payload_equal
from spancall.eval.llm_parity import load_samples
from spancall.eval.hybrid_fill import find_tool_schema
rows=pickle.load(open(OUT+'rows.pkl','rb')); R=json.load(open(OUT+'results_main.json'))
L={'gemma-nr':'google-gemma-4-26b-a4b-it-noreasoning','gemma-r':'google-gemma-4-26b-a4b-it-reasoning','gptoss-low':'openai-gpt-oss-120b-low-reasoning','gptoss-r':'openai-gpt-oss-120b-reasoning','qwen-nr':'qwen4-35b-a3b-noreasoning','qwen-r':'qwen4-35b-a3b-reasoning'}
S={c:load_samples(B+f'rescore_audit/eval_v4/fair_{c}_eval.jsonl')[0] for c in ('hermes','xlam')}
F=lambda r:r['stratum']=='F' and r['kind']!='swap' and not r['leak']
A=lambda r:r['stratum']=='A' and r['kind']!='r7' and not r['leak']
Q={(c,s):[r for r in rows if r['corpus']==c and (F(r) or (s=='S2' and A(r)))] for c in('hermes','xlam') for s in('S1','S2')}
def typed(a,b):
    if type(a)!=type(b): return False
    if isinstance(a,dict): return set(a)==set(b) and all(typed(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(typed(x,y) for x,y in zip(a,b))
    return a==b
eqs={'str per key':lambda r,a,b:set(a)==set(b) and all(str(a[k])==str(b[k]) for k in a),
     'str(dict) incl. key order':lambda r,a,b:str(a)==str(b),
     'json sorted':lambda r,a,b:json.dumps(a,sort_keys=True)==json.dumps(b,sort_keys=True),
     'python ==':lambda r,a,b:a==b,'typed ==':lambda r,a,b:typed(a,b),
     'payload_equal(schema)':lambda r,a,b:payload_equal(a,b,find_tool_schema(S[r['corpus']][r['idx']],r['ub']['tool'])),
     'casefold str':lambda r,a,b:set(a)==set(b) and all(str(a[k]).strip().lower()==str(b[k]).strip().lower() for k in a)}
print('G3/G4 under different readings of "equal payloads"')
for nm,f in eqs.items():
    for (c,s),q in Q.items():
        C=[r for r in q if r['ub']['hit'] and r['mb']['hit'] and not r['ub']['pcx'] and r['ub']['tool']==r['mb']['tool'] and f(r,r['ub']['payload'] or {},r['mb']['payload'] or {})]
        out={e:{a:100*sum(int(r[e]['com'])-int(r[x]['com']) for r in C)/len(q) for a,x in L.items()} for e in('ub','mb')}
        sv=[1-sum(r[x]['pt']+r[x]['ct'] for r in q if r not in C)/sum(r[x]['pt']+r[x]['ct'] for r in q) for x in L.values()] if c=='hermes' and s=='S1' else []
        print(f"  {nm:26s} {c} {s} commit {len(C)}/{len(q)} ={100*len(C)/len(q):.2f}% prec ub {sum(r['ub']['com'] for r in C)} mb {sum(r['mb']['com'] for r in C)} | ub-scored {min(out['ub'].values()):+.2f}..{max(out['ub'].values()):+.2f} gptoss-r {out['ub']['gptoss-r']:+.2f} | mb-scored {min(out['mb'].values()):+.2f}..{max(out['mb'].values()):+.2f}")
print('\nexact ends of every claimed range (my stored values)')
g=lambda c,rs,k,t:[r for r in R['gate'] if (r['corpus'],r['rowset'],r['enc'],r['t'])==(c,rs,k,t)]
for rs in('S1','S2'):
    for c in('hermes','xlam'):
        for k in('ub','mb'):
            z=g(c,rs,k,.9); print(f"  gate .9 {rs} {c} {k}: {100*min(r['diff'] for r in z):+.3f}..{100*max(r['diff'] for r in z):+.3f} | below0 {sum(r['ci'][1]<0 for r in z)} above0 {sum(r['ci'][0]>0 for r in z)} | upper ends {[round(100*r['ci'][1],3) for r in z]} lower {[round(100*r['ci'][0],3) for r in z]} | mean save {100*np.mean([r['tok_save'] for r in z]):.2f} range {100*min(r['tok_save'] for r in z):.1f}-{100*max(r['tok_save'] for r in z):.1f}")
        z=[r for r in R['agree'] if (r['corpus'],r['rowset'],r['eq'])==(c,rs,'agree_str')]
        print(f"  agree {rs} {c}: cover {100*z[0]['cover']:.2f} prec {100*z[0]['prec']:.2f} {100*min(r['diff'] for r in z):+.3f}..{100*max(r['diff'] for r in z):+.3f} below0 {sum(r['ci'][1]<0 for r in z)} above0 {sum(r['ci'][0]>0 for r in z)} uppers {[round(100*r['ci'][1],3) for r in z]} lowers {[round(100*r['ci'][0],3) for r in z]} save {100*min(r['tok_save'] for r in z):.2f}-{100*max(r['tok_save'] for r in z):.2f}")
        for k in('ub','mb'):
            z=[r for r in R['router'] if (r['corpus'],r['rowset'],r['enc'])==(c,rs,k)]; print(f"  router {rs} {c} {k}: {100*min(r['diff'] for r in z):+.2f}..{100*max(r['diff'] for r in z):+.2f} below0 {sum(r['ci'][1]<0 for r in z)} uppers {[round(100*r['ci'][1],2) for r in z]}")
# borderline intervals: seeds and 100k resamples
print('\nborderline intervals, 20 seeds x 10,000 and 1 x 200,000 resamples')
def ci(q,d,nb,seed):
    u,inv=np.unique([r['src'] for r in q],return_inverse=True); rng=np.random.default_rng(seed); s=np.bincount(inv,weights=d,minlength=len(u)); n=np.bincount(inv,minlength=len(u)).astype(float); out=[]
    for a in range(0,nb,10000):
        W=rng.multinomial(len(u),np.full(len(u),1/len(u)),size=min(10000,nb-a)).astype(float); out.append((W@s)/(W@n))
    return np.percentile(np.concatenate(out),[2.5,97.5])*100
def dv(q,e,a,gate): return np.array([(float(r[e]['com'])-float(r[L[a]]['com'])) if gate(r) else 0. for r in q])
t9=lambda e:(lambda r:r[e]['hit'] and not r[e]['pcx'] and r[e]['conf']>=.9)
ag=lambda r:r['ub']['hit'] and r['mb']['hit'] and not r['ub']['pcx'] and r['ub']['tool']==r['mb']['tool'] and r['ub']['payload']==r['mb']['payload']
for nm,q,e,a,gt in (('G1 Hermes mb gemma-r',Q['hermes','S1'],'mb','gemma-r',t9('mb')),('G1 Hermes ub gemma-r',Q['hermes','S1'],'ub','gemma-r',t9('ub')),('G2 xLAM ub qwen-r',Q['xlam','S2'],'ub','qwen-r',t9('ub')),('G2 xLAM ub gemma-r',Q['xlam','S2'],'ub','gemma-r',t9('ub')),('G4 xLAM agree gemma-r',Q['xlam','S2'],'ub','gemma-r',ag),('G4 xLAM agree gemma-nr',Q['xlam','S2'],'ub','gemma-nr',ag),('G4 xLAM agree gptoss-r',Q['xlam','S2'],'ub','gptoss-r',ag),('G5 xLAM mb gptoss-low',Q['xlam','S1'],'mb','gptoss-low',lambda r:r['mb']['hit'])):
    d=dv(q,e,a,gt); cs=np.array([ci(q,d,10000,s) for s in range(20)]); b=ci(q,d,200000,1234)
    # paired sign view: wins/losses on distinct sources
    print(f"  {nm}: diff {100*d.mean():+.3f}; 200k CI [{b[0]:+.3f},{b[1]:+.3f}]; upper end over 20 seeds {cs[:,1].min():+.3f}..{cs[:,1].max():+.3f} (below 0 in {(cs[:,1]<0).sum()}/20); wins {int((d>0).sum())} losses {int((d<0).sum())}")
