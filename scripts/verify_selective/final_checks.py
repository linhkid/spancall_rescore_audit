import sys, pickle, json, re, ast, numpy as np, collections
B='/Users/linhnguyen/Documents/Work/Research/spancall_all/'; OUT=B+'rescore_audit/out/verify_selective/'
sys.path.insert(0,B+'spancall')
from spancall.eval.toolcall.evaluator import payload_equal
from spancall.eval.llm_parity import load_samples
from spancall.eval.hybrid_fill import find_tool_schema
TC=re.compile(r'<tool_call>\s*(.*?)\s*</tool_call>',re.S)
def kind(r):
    md=r.get('metadata') or {}; sid=r['sample_id']; ch=set(md.get('aug_chain') or [])|({md['aug_type']} if md.get('aug_type') else set())
    return 'r7' if 'adversarial_r7' in ch or '::r7' in sid else 'swap' if 'swap_f' in ch or '::swap_' in sid else 'case' if 'paraphrase_f' in ch or sid.endswith('::case') else 'shuffle' if 'shuffle_f' in ch else 'natural'
def leaked(r,sch):
    g=r['ground_truth_calls'][0]
    for c in r.get('recent_context') or []:
        if not str(c.get('key','')).startswith('reply_'): continue
        for m in TC.finditer(str(c.get('value',''))):
            o=None
            for f in (json.loads,ast.literal_eval):
                try: o=f(m.group(1)); break
                except Exception: pass
            if isinstance(o,dict) and o.get('name')==g['tool_name'] and isinstance(o.get('arguments'),dict) and payload_equal(g['arguments'],o['arguments'],sch): return True
    return False
print('A share in the full (Tier 2) splits, same exclusions; "natural" = un-augmented rows only')
for sp in('full_hermes_eval','full_xlam_eval','fair_hermes_eval','fair_xlam_eval'):
    S,raw=load_samples(B+f'rescore_audit/eval_v4/{sp}.jsonl'); c=collections.Counter()
    for s,r in zip(S,raw):
        if not r['ground_truth_calls']: c['nogold']+=1; continue
        k=kind(r)
        if k in('r7','swap'): continue
        sch=find_tool_schema(s,r['ground_truth_calls'][0]['tool_name'])
        if sch is None: c['gold tool missing '+r['stratum']]+=1; continue
        if leaked(r,sch): c['leaked '+r['stratum']]+=1; continue
        c['use '+r['stratum']]+=1
        if k=='natural': c['natural '+r['stratum']]+=1
    print(f"  {sp}: {dict(c)} -> A share {100*c['use A']/(c['use A']+c['use F']):.1f}% ; natural-only {100*c['natural A']/max(1,c['natural A']+c['natural F']):.1f}% ({c['natural A']}/{c['natural A']+c['natural F']})")
# split-half on S2 Hermes with near-copies kept on one side
rows=pickle.load(open(OUT+'rows.pkl','rb')); ev=[json.loads(l) for l in open(B+'rescore_audit/eval_v4/fair_hermes_eval.jsonl')]
norm=lambda s:re.sub(r'\s+',' ',re.sub(r'\d[\d,.]*','#',s.lower())).strip()
L={'gemma-nr':'google-gemma-4-26b-a4b-it-noreasoning','gemma-r':'google-gemma-4-26b-a4b-it-reasoning','gptoss-low':'openai-gpt-oss-120b-low-reasoning','gptoss-r':'openai-gpt-oss-120b-reasoning','qwen-nr':'qwen4-35b-a3b-noreasoning','qwen-r':'qwen4-35b-a3b-reasoning'}
F=lambda r:r['stratum']=='F' and r['kind']!='swap' and not r['leak']; A=lambda r:r['stratum']=='A' and r['kind']!='r7' and not r['leak']
TS=np.array([0,.5,.7,.8,.9,.95,.98,.99,np.inf])
for rs in('S1','S2'):
    q=[r for r in rows if r['corpus']=='hermes' and (F(r) or (rs=='S2' and A(r)))]
    # near-copies: same number-normalised utterance, and all currency requests together
    key=['CURRENCY' if 'convert' in ev[r['idx']]['utterance'].lower() and r['gold_tool']=='convert_currency' else norm(ev[r['idx']]['utterance']) for r in q]
    u,inv=np.unique(key,return_inverse=True); cur=np.array([k=='CURRENCY' for k in key])
    for e in('ub','mb'):
        hit=np.array([r[e]['hit'] and not r[e]['pcx'] for r in q]); conf=np.array([r[e]['conf'] for r in q]); com=np.array([r[e]['com'] for r in q],float); C=hit[:,None]&(conf[:,None]>=TS)
        out=[]; hold=[]
        for a,x in L.items():
            l=np.array([r[x]['com'] for r in q],float); tk=np.array([r[x]['pt']+r[x]['ct'] for r in q],float); D=np.where(C,(com-l)[:,None],0.); rng=np.random.default_rng(77); td=[]; tcur=[]; sv=[]
            for _ in range(200):
                m=np.zeros(len(u),bool); m[rng.permutation(len(u))[:len(u)//2]]=True; m=m[inv]; ok=np.where(D[m].mean(0)[:-1]>=-.01-1e-12)[0]; j=ok[0] if len(ok) else 8
                te=~m; td.append(D[te,j].mean()); tcur.append(cur[te].any()); sv.append((tk[te]*C[te,j]).sum()/tk[te].sum())
            td=np.array(td)*100; tcur=np.array(tcur); out.append((a,td.mean(),np.percentile(td,[2.5,97.5]),(td<-1).mean(),100*np.mean(sv))); hold.append((td[tcur].mean(),td[~tcur].mean()))
        print(f"{rs} hermes {e}, halves split by request text: test diff {min(o[1] for o in out):+.2f}..{max(o[1] for o in out):+.2f}; 2.5th pct {min(o[2][0] for o in out):+.1f}..{max(o[2][0] for o in out):+.1f}; misses 1 pt {100*min(o[3] for o in out):.0f}-{100*max(o[3] for o in out):.0f}%; saving {min(o[4] for o in out):.0f}-{max(o[4] for o in out):.0f}% | mean when the currency requests fall in the test half {min(h[0] for h in hold):+.2f}..{max(h[0] for h in hold):+.2f}, when they fall in the choosing half {min(h[1] for h in hold):+.2f}..{max(h[1] for h in hold):+.2f}")
