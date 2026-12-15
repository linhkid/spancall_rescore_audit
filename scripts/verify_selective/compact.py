import json
R=json.load(open('/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/out/verify_selective/results_main.json'))
for s in('S1','S2'):
    for c in('hermes','xlam'):
        for k in('ub','mb'):
            o=[]
            for t in(0,.5,.7,.8,.9,.95,.98,.99):
                z=[r for r in R['gate'] if (r['corpus'],r['rowset'],r['enc'],r['t'])==(c,s,k,t)]
                o.append(f"t={t}: {100*min(r['diff'] for r in z):+.1f}..{100*max(r['diff'] for r in z):+.1f} (LLM share {100*z[0]['llm_share']:.0f}%, saving {100*min(r['tok_save'] for r in z):.0f}-{100*max(r['tok_save'] for r in z):.0f}%, below0 {sum(r['ci'][1]<0 for r in z)}/6)")
            print(s,c,k,'n',z[0]['n'],'; '.join(o))
