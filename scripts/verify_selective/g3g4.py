import sys, pickle, numpy as np
B='/Users/linhnguyen/Documents/Work/Research/spancall_all/'; OUT=B+'rescore_audit/out/verify_selective/'
sys.path.insert(0,B+'spancall')
from spancall.eval.toolcall.evaluator import payload_equal
from spancall.eval.llm_parity import load_samples
from spancall.eval.hybrid_fill import find_tool_schema
rows=pickle.load(open(OUT+'rows.pkl','rb')); S={c:load_samples(B+f'rescore_audit/eval_v4/fair_{c}_eval.jsonl')[0] for c in('hermes','xlam')}
L={'gemma-nr':'google-gemma-4-26b-a4b-it-noreasoning','gemma-r':'google-gemma-4-26b-a4b-it-reasoning','gptoss-low':'openai-gpt-oss-120b-low-reasoning','gptoss-r':'openai-gpt-oss-120b-reasoning','qwen-nr':'qwen4-35b-a3b-noreasoning','qwen-r':'qwen4-35b-a3b-reasoning'}
F=lambda r:r['stratum']=='F' and r['kind']!='swap' and not r['leak']; A=lambda r:r['stratum']=='A' and r['kind']!='r7' and not r['leak']
def ci(q,d):
    u,inv=np.unique([r['src'] for r in q],return_inverse=True); W=np.random.default_rng(11).multinomial(len(u),np.full(len(u),1/len(u)),size=10000).astype(float)
    return np.percentile((W@np.bincount(inv,weights=d,minlength=len(u)))/(W@np.bincount(inv,minlength=len(u))),[2.5,97.5])*100
base=lambda r:r['ub']['hit'] and r['mb']['hit'] and not r['ub']['pcx'] and r['ub']['tool']==r['mb']['tool']
V={'strict ==':lambda r:base(r) and r['ub']['payload']==r['mb']['payload'],'tolerant payload_equal':lambda r:base(r) and payload_equal(r['ub']['payload'],r['mb']['payload'],find_tool_schema(S[r['corpus']][r['idx']],r['ub']['tool']))}
for nm,f in V.items():
    for c in('hermes','xlam'):
        for s in('S1','S2'):
            q=[r for r in rows if r['corpus']==c and (F(r) or (s=='S2' and A(r)))]; g=np.array([bool(f(r)) for r in q]); o=[]
            for a,x in L.items():
                tk=np.array([r[x]['pt']+r[x]['ct'] for r in q],float); d=np.array([(float(r['ub']['com'])-float(r[x]['com'])) if k else 0. for r,k in zip(q,g)]); o.append((a,100*d.mean(),*ci(q,d),100*tk[g].sum()/tk.sum()))
            print(f"{nm:24s} {c} {s}: cover {100*g.mean():.1f} diff {min(z[1] for z in o):+.2f}..{max(z[1] for z in o):+.2f} below0 {sum(z[3]<0 for z in o)} above0 {sum(z[2]>0 for z in o)} saving {min(z[4] for z in o):.2f}..{max(z[4] for z in o):.2f}")
