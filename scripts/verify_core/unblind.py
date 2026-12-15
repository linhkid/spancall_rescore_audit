import json, collections
OUT = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/out/verify_core/"
L = json.load(open(OUT + "labels.json")); K = json.load(open(OUT + "sheet_KEY_do_not_open_before_labels.json"))
print("leak", collections.Counter(L["leak"].values()))
sw = collections.Counter()
for k, v in L["swap"].items():
    sw[(K[k]["corpus"], K[k][v[0]], {"*": "text states both", "s": "symmetric/order only"}.get(v[1:], "clear"))] += 1
print("swap: text states the ... argument set:"); [print("  ", a, n) for a, n in sorted(sw.items())]
print("clean", collections.Counter((K[k]["corpus"], v) for k, v in L["clean"].items()))
d = collections.Counter()
for k, v in L["dis"].items():
    who = v if v in ("both", "neither") else K[k][v]
    d[(K[k]["corpus"], "scored right: " + K[k]["scored_correct"], "label: " + who)] += 1
print("disagreements"); [print("  ", a, n) for a, n in sorted(d.items())]
for k, v in L["dis"].items():
    who = v if v in ("both", "neither") else K[k][v]
    if who != K[k]["scored_correct"]: print("   ", k, K[k]["sid"], "scored", K[k]["scored_correct"], "label", who)
