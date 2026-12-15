"""xLAM clean rows that SpanCall (ub) gets right and gemma-nr gets wrong, SpanCall's tool all-scalar: are these real LLM errors?"""
import sys, json, random
sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_core")
from core_lib import *
D = Corpus("xlam"); m = LLMS[0]
pool = [i for i in range(D.n) if D.clean[i] and D.com["ub"][i] and not D.com[m][i] and not D.ptool_cx["ub"][i]]
print("pool", len(pool), "llm hit", int(sum(D.hit[m][i] for i in pool)))
R = random.Random(5); R.shuffle(pool)
key = {}; out = []
for j, i in enumerate(pool[:30]):
    r = D.raw[i]; t = next(x for x in r["tools"] if x["name"] == D.gold_tool[i])
    pair = [("gold", D.gold_tool[i], D.gold[i]), ("llm", D.pred[m][i]["tool_name"], D.pred[m][i]["payload"])]; R.shuffle(pair)
    k = "X%02d" % j; key[k] = {"row": i, "sid": D.sid[i], "A": pair[0][0], "B": pair[1][0]}
    out.append("[%s] U> %s\n   T %s(%s)\n   A> %s %s\n   B> %s %s" % (k, r["utterance"][:500], t["name"], "; ".join("%s%s:%s%s '%s'" % (p["name"], "" if p["required"] else "?", p["param_type"], "" if p["default"] is None else "=" + json.dumps(p["default"]), (p["description"] or "")[:110]) for p in t["parameters"]),
               pair[0][1], json.dumps(pair[0][2], ensure_ascii=False), pair[1][1], json.dumps(pair[1][2], ensure_ascii=False)))
open(OUT + "sheet_xllm.txt", "w").write("\n\n".join(out) + "\n")
json.dump(key, open(OUT + "sheet_xllm_KEY.json", "w"), indent=1)
