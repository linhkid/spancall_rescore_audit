"""What differs in the tools of the 32+32 paraphrase rows without a byte-identical parent?"""
import sys as _s; _s.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes"); from vlib import *  # noqa
import collections, pickle
tabs = pickle.load(open(OUT + "/tabs.pkl", "rb"))
sq = lambda s: "".join(str(s).lower().split())
J = lambda o: json.dumps(o, sort_keys=True, ensure_ascii=False, default=str)
def walk(a, b, path, out):
    if type(a) != type(b): out.append((path, a, b)); return
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)): walk(a.get(k), b.get(k), f"{path}.{k}", out)
    elif isinstance(a, list):
        if len(a) != len(b): out.append((path + "#len", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)): walk(x, y, f"{path}[]", out)
    elif a != b: out.append((path, a, b))
for c in ("hermes", "xlam"):
    para = read_jsonl(f"{EVAL}/full_{c}_test_ood_para.jsonl")
    src = {"full_%s_eval" % c: read_jsonl(f"{EVAL}/full_{c}_eval.jsonl"), "full_%s_test_ood_schema" % c: read_jsonl(f"{EVAL}/full_{c}_test_ood_schema.jsonl")}
    full = lambda r: (sq(r["utterance"]), J(r["ground_truth_calls"]), J(r["tools"]), J(r["recent_context"]), r["current_time_iso"])
    S = {full(r) for v in src.values() for r in v}
    byid = collections.defaultdict(list)
    for k, v in src.items():
        for i, r in enumerate(v): byid[r["sample_id"]].append((k, i, r))
    fields = collections.Counter(); ex = []; ntools = collections.Counter(); gold_touched = 0; flips = {"ub": 0, "mb": 0}; n = 0
    for j, r in enumerate(para):
        if full(r) in S: continue
        best = None
        for k, i, x in byid[r["sample_id"][:-6]]:
            if sq(x["utterance"]) != sq(r["utterance"]) or J(x["ground_truth_calls"]) != J(r["ground_truth_calls"]): continue
            o = []; walk(x["tools"], r["tools"], "tools", o)
            if J(x["recent_context"]) != J(r["recent_context"]): o.append(("recent_context", "", ""))
            if best is None or len(o) < len(best[3]): best = (k, i, x, o)
        n += 1
        k, i, x, o = best
        fields[tuple(sorted({p for p, _, _ in o}))] += 1
        gold_touched += J([t for t in x["tools"] if t["name"] == r["ground_truth_calls"][0]["tool_name"]]) != J([t for t in r["tools"] if t["name"] == r["ground_truth_calls"][0]["tool_name"]])
        for b in flips: flips[b] += tabs[k][i][b + "_com"] != tabs[f"full_{c}_test_ood_para"][j][b + "_com"]
        if len(ex) < 6: ex.append((r["sample_id"], [(p, str(a)[:90], str(b)[:90]) for p, a, b in o[:3]]))
    print(c, "orphans", n, "with an id+utterance+gold parent in the filtered files; gold tool definition itself differs in", gold_touched, "; correctness flips", flips)
    for f, v in fields.most_common(): print("   ", v, f)
    for e in ex: print("     ", e)
