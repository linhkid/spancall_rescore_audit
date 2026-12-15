"""Exploration (read-only): what do value mismatches look like, per system, on F rows with the right tool?
Used to design the lenient rule and the error taxonomy. Nothing from the data is executed."""
import json, sys
from collections import Counter, defaultdict
sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts")
import rescore_lib as L

rows = [json.loads(l) for l in open(L.OUT / "tier1_rows.jsonl", encoding="utf-8")]
SYS = ["ub", "mb", "gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]

samples = {}
for split in L.TIER1:
    ss, raws = L.load_split(split)
    for i, s in enumerate(ss):
        samples[(split, i)] = s

def norm_pair(expected, actual, schema):
    """The key/None/default normalisation of the repo's payload_equal; returns (exp, act) dicts or None."""
    if not isinstance(expected, dict) or not isinstance(actual, dict):
        return None
    exp, act = dict(expected), dict(actual)
    if schema is not None:
        for p in getattr(schema, "parameters", []):
            name = getattr(p, "name", None)
            if name is None:
                continue
            if not getattr(p, "required", True):
                d = getattr(p, "default", None)
                if name not in act and d is not None: act[name] = d
                if name not in exp and d is not None: exp[name] = d
                if name not in act and exp.get(name) is None: act[name] = None
                if name not in exp and act.get(name) is None: exp[name] = None
                if name in act and act[name] == d and name not in exp: exp[name] = d
                if name in exp and exp[name] == d and name not in act: act[name] = d
    for k in list(act.keys()):
        if act[k] is None and k not in exp: del act[k]
    for k in list(exp.keys()):
        if exp[k] is None and k not in act: del exp[k]
    return exp, act

def tname(v):
    if isinstance(v, bool): return "bool"
    if isinstance(v, (int, float)): return "num"
    if isinstance(v, str): return "str"
    if isinstance(v, list): return "list"
    if isinstance(v, dict): return "dict"
    if v is None: return "none"
    return type(v).__name__

# 1. sanity: recompute ok / ok_strict
bad = Counter()
types = defaultdict(Counter)
weird = Counter()
examples = defaultdict(list)
for r in rows:
    s = samples[(r["split"], r["row_idx"])]
    assert s.sample_id == r["sample_id"]
    schema = L.gt_schema_of(s)
    for name in SYS:
        x = r["sys"][name]
        tool_ok = x["tool"] == r["gold_tool"]
        ok = bool(x["hit"] and tool_ok and L.payload_equal(r["gold_args"], x["payload"], schema))
        oks = bool(x["hit"] and tool_ok and L.payload_equal_strict(r["gold_args"], x["payload"], schema))
        if ok != x["ok"]: bad[(name, "ok")] += 1
        if oks != x["ok_strict"]: bad[(name, "ok_strict")] += 1
        if x["hit"] and not isinstance(x["payload"], dict):
            weird[(name, "hit with non-dict payload", tname(x["payload"]))] += 1
        if isinstance(x["payload"], dict) and any("." in str(k) for k in x["payload"]):
            weird[(name, "dotted payload", r["stratum"])] += 1
        if r["stratum"] != "F" or not x["hit"] or not tool_ok or x["ok"]:
            continue
        np_ = norm_pair(r["gold_args"], x["payload"], schema)
        if np_ is None:
            weird[(name, "non-dict in norm")] += 1; continue
        exp, act = np_
        if set(exp) != set(act):
            types[name]["KEYSET"] += 1
            continue
        for k in exp:
            if not L._deep_equal(exp[k], act[k]):
                key = f"gold={tname(exp[k])} pred={tname(act[k])}"
                types[name][key] += 1
                if len(examples[(name, key)]) < 8:
                    examples[(name, key)].append((r["corpus"], r["kind"], k, exp[k], act[k]))
print("recompute mismatches vs stored flags:", dict(bad))
print("weird:", dict(weird))
for name in SYS:
    print(name, dict(types[name]))
for (name, key), ex in sorted(examples.items()):
    if name not in ("ub", "gemma_nr", "gptoss_r"):
        continue
    print("---", name, key)
    for e in ex:
        print("    ", json.dumps(e, ensure_ascii=False)[:330])
