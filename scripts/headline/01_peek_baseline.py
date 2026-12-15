import json
b = json.load(open("/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/out/baseline_repro.json"))
print(b.keys())
h = b["tier1_headline"]
print(len(h), sorted(h[0].keys()))
for r in h:
    print(r["split"], r["system"], "n_F", r["n_F"], "exact_F %.4f" % r["exact_F"], "hit_F %.4f" % r["hit_F"], "fhA %.4f" % r["false_hit_A"], "exact_all %.4f" % r["exact_all"], "tok_in", r.get("tok_in_mean"), "tok_out", r.get("tok_out_mean"), "fb", r.get("fallback_rate"))
