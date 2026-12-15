"""Labels for sheet_xllm (all 27 rows of the pool), saved before its key is read and before the claims file is opened."""
import json, collections
OUT = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/out/verify_core/"
lab = dict(X00="both", X01="both", X02="B", X03="B", X04="both", X05="both", X06="both", X07="B", X08="both", X09="B", X10="B", X11="B", X12="B", X13="A",
           X14="both", X15="B", X16="B", X17="both", X18="both", X19="A", X20="both", X21="B", X22="A", X23="B", X24="both", X25="B", X26="A")
assert len(lab) == 27
json.dump(lab, open(OUT + "labels_xllm.json", "w"), indent=1)
K = json.load(open(OUT + "sheet_xllm_KEY.json"))
c = collections.Counter(v if v == "both" else K[k][v] for k, v in lab.items())
print("xLAM clean, ub right, gemma-nr scored wrong, scalar tool: label = which call answers the request:", dict(c))
for k, v in lab.items():
    w = v if v == "both" else K[k][v]
    print("  ", k, K[k]["sid"], w)
