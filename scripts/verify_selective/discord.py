import pickle, json, collections, numpy as np
B='/Users/linhnguyen/Documents/Work/Research/spancall_all/'; OUT=B+'rescore_audit/out/verify_selective/'
rows=pickle.load(open(OUT+'rows.pkl','rb'))
L={'gemma-nr':'google-gemma-4-26b-a4b-it-noreasoning','gemma-r':'google-gemma-4-26b-a4b-it-reasoning','gptoss-low':'openai-gpt-oss-120b-low-reasoning','gptoss-r':'openai-gpt-oss-120b-reasoning','qwen-nr':'qwen4-35b-a3b-noreasoning','qwen-r':'qwen4-35b-a3b-reasoning'}
ev={c:[json.loads(l) for l in open(B+f'rescore_audit/eval_v4/fair_{c}_eval.jsonl')] for c in ('hermes','xlam')}
F=lambda r:r['stratum']=='F' and r['kind']!='swap' and not r['leak']
A=lambda r:r['stratum']=='A' and r['kind']!='r7' and not r['leak']
com=lambda r,k,t:r[k]['hit'] and not r[k]['pcx'] and r[k]['conf']>=t
strq=lambda a,b:isinstance(a,dict) and isinstance(b,dict) and set(a)==set(b) and all(str(a[k])==str(b[k]) for k in a)
agr=lambda r:r['ub']['hit'] and r['mb']['hit'] and not r['ub']['pcx'] and r['ub']['tool']==r['mb']['tool'] and strq(r['ub']['payload'],r['mb']['payload'])
for c in ('hermes','xlam'):
    for nm,f in (('cleanF',F),('A',A)):
        Q=[r for r in rows if r['corpus']==c and f(r)]
        print(f'\n== {c} {nm} n={len(Q)}; abstain_md',dict(collections.Counter(r['abstain_md'] for r in Q)))
        print('  accuracy on these rows: ub',round(100*np.mean([r['ub']['com'] for r in Q]),1),'mb',round(100*np.mean([r['mb']['com'] for r in Q]),1),{a:round(100*np.mean([r[s]['com'] for r in Q]),1) for a,s in L.items()})
        for g,fn in (('ub t=.9',lambda r:com(r,'ub',.9)),('mb t=.9',lambda r:com(r,'mb',.9)),('ub t=.99',lambda r:com(r,'ub',.99)),('mb t=.99',lambda r:com(r,'mb',.99)),('agree',agr)):
            e='mb' if g.startswith('mb') else 'ub'; C=[r for r in Q if fn(r)]
            print(f"  {g}: commit {len(C)}/{len(Q)} prec {sum(r[e]['com'] for r in C)}/{len(C)} tool-right {sum(r[e]['tool_ok'] for r in C)} |",{a:f"w{sum(r[e]['com'] and not r[s]['com'] for r in C)}/l{sum(r[s]['com'] and not r[e]['com'] for r in C)}" for a,s in L.items()})
# what are the A rows that get committed with high confidence?
print('\n---- Hermes A rows committed at ub conf>=.9, scored wrong: gold tool counts')
C=[r for r in rows if r['corpus']=='hermes' and A(r) and com(r,'ub',.9) and not r['ub']['com']]
print(len(C),collections.Counter(r['gold_tool'] for r in C).most_common(15)); print(collections.Counter(r['config'] for r in C)); print('sources',len({r['src'] for r in C}))
for r in C[:14]:
    e=ev['hermes'][r['idx']]
    print('*',r['idx'],r['kind'],'| utt:',e['utterance'][:260].replace('\n',' '),'\n   gold',r['gold_tool'],json.dumps(r['gold_args'],ensure_ascii=False)[:260],'\n   ub  ',r['ub']['tool'],json.dumps(r['ub']['payload'],ensure_ascii=False)[:260],round(r['ub']['conf'],4),'\n   gem ',r[L['gemma-nr']]['tool'],json.dumps(r[L['gemma-nr']]['payload'],ensure_ascii=False)[:260],r[L['gemma-nr']]['com'])
