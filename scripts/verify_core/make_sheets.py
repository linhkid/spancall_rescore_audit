"""Blind label sheets. The key (which call is which system / which gold) is written separately."""
import sys, json, random
sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_core")
from core_lib import *

C = {c: Corpus(c) for c in CORPORA}
R = random.Random(41)
key = {}
sheets = {"leak": [], "swap": [], "clean": [], "dis": []}


def brief_tool(t):
    return t["name"] + "(" + ", ".join("%s%s:%s%s%s" % (p["name"], "" if p["required"] else "?", p["param_type"],
                                                      "" if p.get("default") is None else "=" + json.dumps(p["default"]),
                                                      "" if not p.get("enum") else " in " + json.dumps(p["enum"])[:80]) for p in t["parameters"]) + ")"


def tool_desc(raw, names):
    out = []
    for t in raw["tools"]:
        if t["name"] in names:
            out.append("   T %s :: %s" % (brief_tool(t), "; ".join("%s=%s" % (p["name"], (p["description"] or "")[:90]) for p in t["parameters"])))
        else:
            out.append("   t %s" % t["name"])
    return "\n".join(out)


def convo(raw, cap=260):
    T = {c["key"]: c["value"] for c in raw["recent_context"]}
    return "\n".join("   %s> %s" % (k, str(v).replace("\n", " ")[:cap]) for k, v in T.items())


call = lambda t, a: "%s %s" % (t, json.dumps(a, ensure_ascii=False))

# 1. leaked non-swap Hermes rows: is the stored gold what the FINAL user turn asks for?
D = C["hermes"]
pool = [i for i in range(D.n) if D.leak[i] and not D.swap[i]]
for j, i in enumerate(R.sample(pool, 30)):
    k = "L%02d" % j
    key[k] = {"corpus": "hermes", "row": i, "sid": D.sid[i], "kind": str(D.kind[i])}
    sheets["leak"].append("[%s]\n%s\n   FINAL USER TURN> %s\n   GOLD> %s" % (k, convo(D.raw[i]), D.raw[i]["utterance"][:400], call(D.gold_tool[i], D.gold[i])))

# 2. swap rows: which of two argument sets does the text state?
j = 0
for c in CORPORA:
    D = C[c]
    for i in R.sample([i for i in range(D.n) if D.swap[i]], 12):
        k = "S%02d" % j; j += 1
        pair = [("stored", D.gold[i]), ("swapped", D.gold_swapped[i])]
        R.shuffle(pair)
        key[k] = {"corpus": c, "row": i, "sid": D.sid[i], "A": pair[0][0], "B": pair[1][0]}
        sheets["swap"].append("[%s] %s\n   U> %s\n   A> %s\n   B> %s" % (k, c, D.raw[i]["utterance"][:1500], call(D.gold_tool[i], pair[0][1]), call(D.gold_tool[i], pair[1][1])))

# 3. clean rows: is the stored gold right?
j = 0
for c in CORPORA:
    D = C[c]
    for i in R.sample([i for i in range(D.n) if D.clean[i]], 20):
        k = "C%02d" % j; j += 1
        key[k] = {"corpus": c, "row": i, "sid": D.sid[i]}
        sheets["clean"].append("[%s] %s\n   U> %s\n%s\n   GOLD> %s" % (k, c, D.raw[i]["utterance"][:1800], tool_desc(D.raw[i], {D.gold_tool[i]}), call(D.gold_tool[i], D.gold[i])))

# 4. clean rows where exactly one of (ub, gemma-nr) is scored correct and both committed
m = LLMS[0]
j = 0
for c in CORPORA:
    D = C[c]
    pool = [i for i in range(D.n) if D.clean[i] and D.hit["ub"][i] and D.hit[m][i] and D.com["ub"][i] != D.com[m][i]]
    print(c, "disagreement pool", len(pool), "ub right", int(sum(D.com["ub"][i] for i in pool)), "llm right", int(sum(D.com[m][i] for i in pool)))
    for i in R.sample(pool, 20):
        k = "D%02d" % j; j += 1
        pair = [("ub", D.pred["ub"][i]), ("llm", D.pred[m][i])]
        R.shuffle(pair)
        key[k] = {"corpus": c, "row": i, "sid": D.sid[i], "A": pair[0][0], "B": pair[1][0], "scored_correct": "ub" if D.com["ub"][i] else "llm"}
        sheets["dis"].append("[%s] %s\n   U> %s\n%s\n   A> %s\n   B> %s" % (k, c, D.raw[i]["utterance"][:1800], tool_desc(D.raw[i], {pair[0][1]["tool_name"], pair[1][1]["tool_name"]}),
                                                                      call(pair[0][1]["tool_name"], pair[0][1]["payload"]), call(pair[1][1]["tool_name"], pair[1][1]["payload"])))
R.shuffle(sheets["dis"])
for n, s in sheets.items():
    open(OUT + "sheet_%s.txt" % n, "w").write("\n\n".join(s) + "\n")
json.dump(key, open(OUT + "sheet_KEY_do_not_open_before_labels.json", "w"), indent=1)
print({n: len(s) for n, s in sheets.items()})
