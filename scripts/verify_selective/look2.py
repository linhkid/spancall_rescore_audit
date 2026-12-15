import json, collections
B='/Users/linhnguyen/Documents/Work/Research/spancall_all/'
def rd(p): return [json.loads(l) for l in open(p,encoding='utf-8')]
def short(o,n=1800):
    s=json.dumps(o,ensure_ascii=False); return s[:n]+(' ...[%d]'%len(s) if len(s)>n else '')
sl=['google-gemma-4-26b-a4b-it-noreasoning','google-gemma-4-26b-a4b-it-reasoning','openai-gpt-oss-120b-low-reasoning','openai-gpt-oss-120b-reasoning','qwen4-35b-a3b-noreasoning','qwen4-35b-a3b-reasoning']
for sp in ('fair_hermes_eval','fair_xlam_eval'):
    ev=rd(B+f'rescore_audit/eval_v4/{sp}.jsonl')
    ids={r['sample_id'] for r in ev}
    for s in sl:
        p=rd(B+f'spancall/results/v4_eval/llm/{s}/{sp}_preds.jsonl')
        pi=[r['sample_id'] for r in p]
        print(sp,s,len(p),'uniq',len(set(pi)),'missing',len(ids-set(pi)),'extra',len(set(pi)-ids),
              'keys',collections.Counter(tuple(sorted(r)) for r in p).most_common(1)[0],
              'hit',collections.Counter(r.get('hit') for r in p),
              'ptok none',sum((r.get('features') or {}).get('prompt_tokens') is None for r in p),
              'ptok 0',sum((r.get('features') or {}).get('prompt_tokens')==0 for r in p),
              'ctok 0',sum((r.get('features') or {}).get('completion_tokens')==0 for r in p))
ev=rd(B+'rescore_audit/eval_v4/fair_hermes_eval.jsonl')
print(short(ev[0],3000)); print()
print(short(ev[900],3000)); print()
p=rd(B+'spancall/results/v4_eval/spancall_v4_ultrabert_32k/preds_fair_hermes_eval_twostep.jsonl')
print(short(p[0],2000)); print()
p=rd(B+'spancall/results/v4_eval/llm/openai-gpt-oss-120b-reasoning/fair_hermes_eval_preds.jsonl')
print(short(p[0],2000)); print(short(p[1],2000))
print(open(B+'spancall/results/v4_eval/llm/openai-gpt-oss-120b-reasoning/summary.json').read())
