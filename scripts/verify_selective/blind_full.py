import json
B='/Users/linhnguyen/Documents/Work/Research/spancall_all/'; OUT=B+'rescore_audit/out/verify_selective/'
k={x['n']:x for x in json.load(open(OUT+'blind_key.json'))}
for n in (32,35,64,75):
    x=k[n]; e=[json.loads(l) for l in open(B+f"rescore_audit/eval_v4/fair_{x['corpus']}_eval.jsonl")][x['idx']]
    print('#',n,'\n',e['utterance'][850:2600],'\n')   # only the text cut from the sheet; no gold, no system names
