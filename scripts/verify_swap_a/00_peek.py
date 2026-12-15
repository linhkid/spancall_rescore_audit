import json, collections
R="/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/"
for f in ["eval_v4/fair_hermes_eval.jsonl","eval_v4/fair_xlam_eval.jsonl","raw_jsonl/hermes_eval.jsonl","raw_jsonl/hermes_test_ood_schema.jsonl","raw_jsonl/xlam_eval.jsonl","raw_jsonl/xlam_test_ood_schema.jsonl"]:
    rows=[json.loads(l) for l in open(R+f)]
    print("=====",f,len(rows), "unique ids", len({r["sample_id"] for r in rows}))
    print(" keys", sorted(rows[0].keys()))
    c=collections.Counter()
    ids=collections.Counter()
    for r in rows:
        m=r.get("metadata") or {}
        if isinstance(m,str): m=json.loads(m)
        c[(r.get("stratum"), m.get("aug_type"), str(m.get("aug_chain")))]+=1
        sid=r["sample_id"]; parts=sid.split("::")
        suf=tuple("swap_*" if p.startswith("swap_") else p for p in parts[2:])
        ids[suf]+=1
    for k,v in c.most_common(40): print("   ",v,k)
    print("  id suffixes:")
    for k,v in ids.most_common(40): print("   ",v,k)
    print(" meta keys", sorted(m.keys()))
