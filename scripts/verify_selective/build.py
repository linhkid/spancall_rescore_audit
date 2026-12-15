"""Own per-row table for the 'selective' check. Reads only eval files with gold + stored predictions."""
import sys, json, re, pickle, collections, ast
B='/Users/linhnguyen/Documents/Work/Research/spancall_all/'
sys.path.insert(0,B+'spancall')
from spancall.eval.toolcall.evaluator import payload_equal
from spancall.eval.llm_parity import load_samples
from spancall.eval.hybrid_fill import is_complex_tool, find_tool_schema
from spancall.lean.eval_p1 import classify_sample_complexity, classify_eval_cohort
OUT=B+'rescore_audit/out/verify_selective/'
LLMS=['google-gemma-4-26b-a4b-it-noreasoning','google-gemma-4-26b-a4b-it-reasoning','openai-gpt-oss-120b-low-reasoning','openai-gpt-oss-120b-reasoning','qwen4-35b-a3b-noreasoning','qwen4-35b-a3b-reasoning']
ENC={'ub':'spancall_v4_ultrabert_32k','mb':'spancall_v4_modernbert_8k'}
rd=lambda p:[json.loads(l) for l in open(p,encoding='utf-8')]
TC=re.compile(r'<tool_call>\s*(.*?)\s*</tool_call>',re.S)

def parse_calls(text):
    """every <tool_call>{...}</tool_call> in a reply; returns list of (name,args) and number unparsable"""
    out=[];bad=0
    for m in TC.finditer(text):
        s=m.group(1)
        o=None
        for f in (json.loads, ast.literal_eval):
            try: o=f(s); break
            except Exception: pass
        if o is None: bad+=1; continue
        for c in (o if isinstance(o,list) else [o]):
            if isinstance(c,dict):
                a=c.get('arguments',c.get('parameters'))
                if isinstance(a,str):
                    try: a=json.loads(a)
                    except Exception: pass
                out.append((c.get('name'),a))
    return out,bad

def kind(r):
    md=r.get('metadata') or {}; sid=r['sample_id']
    ch=set(md.get('aug_chain') or []); 
    if md.get('aug_type'): ch.add(md['aug_type'])
    if 'adversarial_r7' in ch or '::r7' in sid: return 'r7'
    if 'swap_f' in ch or '::swap_' in sid: return 'swap'
    if 'paraphrase_f' in ch or sid.endswith('::case'): return 'case'
    if 'shuffle_f' in ch: return 'shuffle'
    return 'natural'

rows=[];info={}
for corpus,sp in (('hermes','fair_hermes_eval'),('xlam','fair_xlam_eval')):
    samples,raw=load_samples(B+f'rescore_audit/eval_v4/{sp}.jsonl')
    enc={k:rd(B+f'spancall/results/v4_eval/{d}/preds_{sp}_twostep.jsonl') for k,d in ENC.items()}
    llm={}
    for s in LLMS:
        p=rd(B+f'spancall/results/v4_eval/llm/{s}/{sp}_preds.jsonl')
        assert len({x['sample_id'] for x in p})==len(p)
        llm[s]={x['sample_id']:x for x in p}
    for k in enc: assert [x['sample_id'] for x in enc[k]]==[x['sample_id'] for x in raw]
    nogold=0; unpars=0
    byid=collections.defaultdict(list)
    for i,(sm,r) in enumerate(zip(samples,raw)):
        sid=r['sample_id']; byid[sid].append(i)
        g=r['ground_truth_calls'][0]; gt=g['tool_name']; ga=g['arguments']
        sch=find_tool_schema(sm,gt); nogold+=(sch is None)
        leak_tol=leak_strict=False
        for c in (r.get('recent_context') or []):
            if not str(c.get('key','')).startswith('reply_'): continue
            calls,bad=parse_calls(str(c.get('value',''))); unpars+=bad
            for n,a in calls:
                if n!=gt or not isinstance(a,dict): continue
                if a==ga: leak_strict=True
                if payload_equal(ga,a,sch): leak_tol=True
        e=dict(corpus=corpus,idx=i,sid=sid,src='::'.join(sid.split('::')[:2]),stratum=r['stratum'],kind=kind(r),
               leak=leak_tol,leak_strict=leak_strict,cx=classify_sample_complexity(r),cohort=classify_eval_cohort(r),
               n_tools=len(r['tools']),gold_in_tools=sch is not None,gold_tool=gt,gold_args=ga,gold_call_id=g.get('call_id'),
               config=(r.get('metadata') or {}).get('config'),abstain_md=(r.get('metadata') or {}).get('abstain_reason'))
        def score(p):
            eq=bool(payload_equal(ga,p.get('payload'),sch)) and p.get('tool_name')==gt
            return eq, eq and bool(p.get('hit'))
        for k in ENC:
            p=enc[k][i]; off,com=score(p)
            ps=find_tool_schema(sm,p.get('tool_name'))
            e[k]=dict(hit=bool(p['hit']),tool=p.get('tool_name'),payload=p.get('payload'),conf=float(p['confidence']),margin=p.get('joint_margin'),
                      off=off,com=com,pcx=is_complex_tool(ps),tool_found=ps is not None,reason=p.get('abstain_reason'),tool_ok=p.get('tool_name')==gt)
        for s in LLMS:
            p=llm[s][sid]; off,com=score(p); f=p.get('features') or {}
            e[s]=dict(hit=bool(p.get('hit')),tool=p.get('tool_name'),payload=p.get('payload'),off=off,com=com,pt=f.get('prompt_tokens') or 0,ct=f.get('completion_tokens') or 0,
                      err=f.get('llm_error'),ncalls=len(p.get('calls') or []),reason=p.get('abstain_reason'))
        rows.append(e)
    # duplicates
    dup={k:v for k,v in byid.items() if len(v)>1}
    same=sum(all(json.dumps(raw[a],sort_keys=True)==json.dumps(raw[v[0]],sort_keys=True) for a in v) for v in dup.values())
    core=lambda r:json.dumps([r['utterance'],r['tools'],r['ground_truth_calls'],r['recent_context']],sort_keys=True)
    samecore=sum(all(core(raw[a])==core(raw[v[0]]) for a in v) for v in dup.values())
    info[sp]=dict(n=len(raw),dup_ids=len(dup),dup_rows=sum(len(v) for v in dup.values()),dup_fully_identical=same,dup_same_core=samecore,gold_tool_missing=nogold,unparsable_toolcalls=unpars)
pickle.dump(rows,open(OUT+'rows.pkl','wb'))
print(json.dumps(info,indent=1))

# ------- reproduce published cells (official exact, F rows) -----------------
def pct(x): return round(100*x,2)
for corpus in ('hermes','xlam'):
    R=[r for r in rows if r['corpus']==corpus]; F=[r for r in R if r['stratum']=='F']
    print('\n#',corpus,'rows',len(R),'F',len(F))
    print(' kinds F',dict(collections.Counter(r['kind'] for r in F)),' A',dict(collections.Counter(r['kind'] for r in R if r['stratum']=='A')))
    print(' leaked (tolerant/strict) F',sum(r['leak'] for r in F),sum(r['leak_strict'] for r in F),'A',sum(r['leak'] for r in R if r['stratum']=='A'),sum(r['leak_strict'] for r in R if r['stratum']=='A'))
    cl=[r for r in F if r['kind']!='swap' and not r['leak']]
    an=[r for r in R if r['stratum']=='A' and r['kind']!='r7' and not r['leak']]
    print(' clean F',len(cl),'sources',len({r['src'] for r in cl}),'| A non-r7 non-leaked',len(an),'| larger set',len(cl)+len(an),'sources',len({r['src'] for r in cl+an}))
    print(' clean F kinds',dict(collections.Counter(r['kind'] for r in cl)),'cx',dict(collections.Counter(r['cx'] for r in cl)),'gold tool missing',sum(not r['gold_in_tools'] for r in cl))
    print(' A add kinds',dict(collections.Counter(r['kind'] for r in an)),'cx',dict(collections.Counter(r['cx'] for r in an)),'gold tool missing',sum(not r['gold_in_tools'] for r in an),'cohort',dict(collections.Counter(r['cohort'] for r in an)))
    for k in ('ub','mb'):
        print(f" {k}: F official {pct(sum(r[k]['off'] for r in F)/len(F))} committed {pct(sum(r[k]['com'] for r in F)/len(F))} | clean F com {pct(sum(r[k]['com'] for r in cl)/len(cl))} hit {pct(sum(r[k]['hit'] for r in cl)/len(cl))} | +A set com {pct(sum(r[k]['com'] for r in cl+an)/len(cl+an))}")
    for s in LLMS:
        tt=lambda Q:sum(r[s]['pt']+r[s]['ct'] for r in Q)
        line=f" {s:42s} F off {pct(sum(r[s]['off'] for r in F)/len(F))} com {pct(sum(r[s]['com'] for r in F)/len(F))} cleanF com {pct(sum(r[s]['com'] for r in cl)/len(cl))} tok/row {tt(R)/len(R):.1f}"
        for k in ('ub','mb'):
            rs=sum((r[s]['off'] if (not r[k]['hit'] or r[k]['pcx']) else r[k]['off']) for r in F)/len(F)
            ro=sum((r[k]['off'] if r[k]['hit'] else r[s]['off']) for r in F)/len(F)
            t=sum(r[s]['pt']+r[s]['ct'] for r in R if (not r[k]['hit'] or r[k]['pcx']))/len(R)
            line+=f" | {k} Router {pct(ro)} R+S {pct(rs)} tok {t:.1f}"
        print(line)
    print(' llm off!=com rows',{s:sum(r[s]['off']!=r[s]['com'] for r in R) for s in LLMS},' errs',{s:sum(bool(r[s]['err']) for r in R) for s in LLMS})
    print(' predicted tool not in list',{k:sum(not r[k]['tool_found'] for r in R) for k in ('ub','mb')},'of which hit',{k:sum(r[k]['hit'] and not r[k]['tool_found'] for r in R) for k in ('ub','mb')})
