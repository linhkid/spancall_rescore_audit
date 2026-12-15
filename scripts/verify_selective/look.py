import json, collections
B='/Users/linhnguyen/Documents/Work/Research/spancall_all/'
def rd(p): return [json.loads(l) for l in open(p,encoding='utf-8')]
for sp in ('fair_hermes_eval','fair_xlam_eval'):
    ev=rd(B+f'rescore_audit/eval_v4/{sp}.jsonl')
    print('=====',sp,len(ev),'unique ids',len({r['sample_id'] for r in ev}))
    print('keys',collections.Counter(tuple(sorted(r)) for r in ev).most_common(3))
    print('stratum',collections.Counter(r['stratum'] for r in ev))
    print('metadata keys',collections.Counter(k for r in ev for k in (r.get('metadata') or {})).most_common(40))
    print('aug_type',collections.Counter((r['stratum'],str((r.get('metadata') or {}).get('aug_type'))) for r in ev).most_common(20))
    print('aug_chain',collections.Counter((r['stratum'],str((r.get('metadata') or {}).get('aug_chain'))) for r in ev).most_common(20))
    suff=collections.Counter('::'.join(x if not x.startswith('swap_') else 'swap_*' for x in r['sample_id'].split('::')[2:]) for r in ev)
    print('id suffix',suff.most_common(20))
    print('n gold calls',collections.Counter(len(r['ground_truth_calls']) for r in ev))
    print('gold call keys',collections.Counter(tuple(sorted(r['ground_truth_calls'][0])) for r in ev if r['ground_truth_calls']).most_common(4))
    for m in ('ultrabert_32k','modernbert_8k'):
        pr=rd(B+f'spancall/results/v4_eval/spancall_v4_{m}/preds_{sp}_twostep.jsonl')
        print(m,len(pr),'order ok',all(a['sample_id']==b['sample_id'] for a,b in zip(ev,pr)))
        print('  keys',collections.Counter(tuple(sorted(r)) for r in pr).most_common(3))
        print('  hit',collections.Counter(r['hit'] for r in pr),'conf none',sum(r.get('confidence') is None for r in pr), 'conf None & hit',sum(r.get('confidence') is None and r['hit'] for r in pr))
        cs=sorted(r['confidence'] for r in pr if r['hit'] and r.get('confidence') is not None)
        print('  conf on hits q',[round(cs[int(q*(len(cs)-1))],4) for q in (0,.1,.25,.5,.75,.9,1)])
        print('  hit w/o payload',sum(r['hit'] and r.get('payload') is None for r in pr),'nonhit w payload',sum((not r['hit']) and r.get('payload') is not None for r in pr))
