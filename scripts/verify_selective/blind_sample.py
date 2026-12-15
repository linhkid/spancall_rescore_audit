"""Discordant rows at t=.9 (exactly one of SpanCall / LLM scored right). Order shuffled, identities and gold hidden in key file (not printed)."""
import pickle, json, random, collections
B='/Users/linhnguyen/Documents/Work/Research/spancall_all/'; OUT=B+'rescore_audit/out/verify_selective/'
rows=pickle.load(open(OUT+'rows.pkl','rb'))
H={'gemma-nr':'google-gemma-4-26b-a4b-it-noreasoning','gptoss-r':'openai-gpt-oss-120b-reasoning','qwen-r':'qwen4-35b-a3b-reasoning'}
ev={c:[json.loads(l) for l in open(B+f'rescore_audit/eval_v4/fair_{c}_eval.jsonl')] for c in ('hermes','xlam')}
F=lambda r:r['stratum']=='F' and r['kind']!='swap' and not r['leak']
A=lambda r:r['stratum']=='A' and r['kind']!='r7' and not r['leak']
com=lambda r,k,t:r[k]['hit'] and not r[k]['pcx'] and r[k]['conf']>=t
rng=random.Random(777)
def cands(c,f):
    out=[]
    for r in rows:
        if r['corpus']!=c or not f(r): continue
        if c=='hermes' and A(r) and r['gold_tool']=='convert_currency': continue
        opts=[(e,a,r[e]['com']) for e in('ub','mb') if com(r,e,.9) for a,s in H.items() if r[e]['com']!=r[s]['com']]
        if opts:
            side=collections.defaultdict(list)
            for o in opts: side[o[2]].append(o)
            out.append((r,side))
    return out
def pick(L,want,nmax):
    L=[(r,s[want]) for r,s in L if want in s]; seen=set(); u=[]
    rng.shuffle(L)
    for r,s in L:
        if r['src'] in seen: continue
        seen.add(r['src']); e,a,w=rng.choice(s); u.append((r,e,a,w))
    return u[:nmax],len(u)
items=[];tot={}
for c,f,nm,nw,nl in (('hermes',F,'hermes-F',12,12),('xlam',F,'xlam-F',20,20),('xlam',A,'xlam-A',0,14)):
    L=cands(c,f)
    for want,n in ((True,nw),(False,nl)):
        p,t=pick(L,want,n); tot[nm,'win' if want else 'loss']=(len(p),t)
        items+=[(nm,)+x for x in p]
rng.shuffle(items)
def clean(v):
    if isinstance(v,float) and v==int(v): return int(v)
    if isinstance(v,str) and False: return v
    if isinstance(v,list): return [clean(x) for x in v]
    if isinstance(v,dict): return {k:clean(x) for k,x in v.items()}
    return v
key=[]
with open(OUT+'blind_sheet.txt','w') as fh:
    for n,(nm,r,e,a,w) in enumerate(items,1):
        E=ev[r['corpus']][r['idx']]; s=H[a]; first=rng.random()<.5
        P={'sc':(r[e]['tool'],r[e]['payload']),'llm':(r[s]['tool'],r[s]['payload'])}
        o=('sc','llm') if first else ('llm','sc'); key.append(dict(n=n,group=nm,idx=r['idx'],corpus=r['corpus'],enc=e,llm=a,sc_right=w,X=o[0],Y=o[1]))
        fh.write(f'\n#{n} date {E["current_time_iso"]}\nUTT: {E["utterance"][:900]}\n')
        for x in E['recent_context'][:8]: fh.write(f'  ctx {x["key"]}: {str(x["value"])[:260]}\n'.replace('\n ','\n '))
        for t in E['tools']:
            if t['name'] in {P['sc'][0],P['llm'][0]}:
                fh.write(f'  TOOL {t["name"]}: {t["description"][:160]}\n')
                for q in t['parameters']: fh.write(f'     - {q["name"]} ({q["param_type"]}{"" if q["required"] else ", optional, default="+repr(q["default"])}) {str(q["description"])[:170]}{" enum="+str(q["enum"]) if q["enum"] else ""}\n')
        for lab,k in (('X',o[0]),('Y',o[1])):
            t,p=P[k]; p={kk:clean(p[kk]) for kk in sorted(p)} if isinstance(p,dict) else p
            fh.write(f'  {lab}: {t} {json.dumps(p,ensure_ascii=False)}\n')
json.dump(key,open(OUT+'blind_key.json','w'),indent=1)
print('sampled (of available distinct sources):',tot,'total',len(items))
