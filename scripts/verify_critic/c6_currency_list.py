import sys; sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_critic")
from cload import *; import collections
D = cached("fair_hermes_eval")
S = [r for r in D if r["stratum"] == "A" and r["gt"] == "convert_currency" and r["kind"] != "r7" and not r["leaked"]]
print(len(S), collections.Counter(r["utt"] for r in S).most_common())
for b in SC:
    ct = collections.Counter()
    for r in S:
        g = r["ga"]; p = r["sys"][b]["pay"]; ct[(json.dumps({k: g[k] for k in sorted(g)}), json.dumps({k: p[k] for k in sorted(p)}), r["sys"][b]["hit"])] += 1
    print(b); [print("   ", v, k) for k, v in ct.most_common()]
P = lambda r, b: json.dumps(r["sys"][b]["pay"], sort_keys=True)
print("pass agreement (same tool, equal payload):", sum(r["sys"]["ub"]["hit"] and r["sys"]["mb"]["hit"] and r["sys"]["ub"]["tool"] == r["sys"]["mb"]["tool"] and P(r, "ub") == P(r, "mb") for r in S))
print("conf >= 0.9: ub", sum(r["sys"]["ub"]["conf"] >= .9 for r in S), "mb", sum(r["sys"]["mb"]["conf"] >= .9 for r in S))
