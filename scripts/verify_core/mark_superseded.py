import json
OUT = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/out/verify_core/"
A = json.load(open(OUT + "attack_values.json")); B = {}
for k, v in A.items(): B[("SUPERSEDED (schema defaults were not normalised) - use attack3_values.json: " + k) if k.startswith("4") else k] = v
json.dump(B, open(OUT + "attack_values.json", "w"), indent=1)
print([k for k in B if k.startswith("SUPERSEDED")])
V = json.load(open(OUT + "core_values.json"))
for m in ["ub", "mb"]: print(m, V["systems"][m]["n_correct"])
A2 = json.load(open(OUT + "attack2_values.json")); A1 = B; A3 = json.load(open(OUT + "attack3_values.json"))
g = A2["9 clean + leaked rows whose final turn asks for the gold"]["SpanCall"]; k = max(g, key=lambda q: g[q][0][2]); print("variant 9 tightest macro", k, [round(100 * x, 1) for x in g[k][0]], [round(100 * x, 1) for x in g[k][1][2]])
for n in ["5 clean rows where ub committed", "5 clean rows where mb committed"]:
    b = n.split()[4]; r = A3[n]["SpanCall|%s|xlam" % b]; print(n, b, "xlam", [[round(100 * y, 1) for y in x] for x in r])
th = A1["7 thresholds"]
for t in ["R", "RS"]: 
    q = max((k for k in th if k.split("|")[2] == t), key=lambda k: th[k]["macro_gain"]); print("best threshold", t, q, {a: round(b, 4) for a, b in th[q].items()})
