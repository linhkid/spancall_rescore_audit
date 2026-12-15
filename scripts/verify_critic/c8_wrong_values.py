import sys; sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_critic")
from cload import *; from cload import _deep_equal
import collections, random
D = {"hermes": cached("fair_hermes_eval"), "xlam": cached("fair_xlam_eval")}
norm = lambda v: str(v).strip().lower().strip("\"'`.,;:!?")
def eff(tool, pay):
    """payload with optional defaults filled in, as payload_equal does"""
    o = dict(pay)
    for p in tool["parameters"]:
        if not p.get("required", True) and p.get("default") is not None and p["name"] not in o: o[p["name"]] = p["default"]
    return o
def num_in(v, text):
    try: f = float(v)
    except Exception: return False
    import re
    return any(abs(float(x.replace(",", "")) - f) < 1e-9 for x in re.findall(r"-?\d[\d,]*\.?\d*", text) if x.replace(",", "").replace("-", "").replace(".", ""))
res = {}; ex = collections.defaultdict(list)
for c in D:
    for k in list(SC) + LL:
        rows = collections.Counter(); args = collections.Counter(); nrow = 0
        for r in D[c]:
            s = r["sys"][k]
            if not (r["clean"] and s["hit"] and not s["ok"] and s["tool"] == r["gt"] and isinstance(s["pay"], dict)): continue
            t = next(x for x in r["raw_tools"] if x["name"] == r["gt"]); pm = {p["name"]: p for p in t["parameters"]}
            g, p = eff(t, r["ga"]), eff(t, s["pay"]); types = set()
            for a in sorted(set(g) | set(p)):
                if a in g and a in p and _deep_equal(g[a], p[a]): continue
                ga, pa, d = g.get(a), p.get(a), pm.get(a, {})
                is_def = a not in s["pay"] or (d.get("default") is not None and _deep_equal(pa, d.get("default")))
                if a not in g: ty = "extra argument"
                elif a not in p: ty = "argument missing"
                elif is_def and not num_in(pa, r["utt"]) and (not isinstance(pa, str) or not pa.strip() or norm(pa) not in r["utt"].lower()): ty = "schema default sent, value in gold differs"
                elif isinstance(ga, (list, dict)) or isinstance(pa, (list, dict)): ty = "array/object"
                elif isinstance(ga, str) and isinstance(pa, str) and (norm(ga) == norm(pa)): ty = "case or punctuation only"
                elif isinstance(ga, str) and isinstance(pa, str) and norm(pa) and (norm(pa) in norm(ga)): ty = "cut short"
                elif isinstance(ga, str) and isinstance(pa, str) and norm(ga) and (norm(ga) in norm(pa)): ty = "too long"
                elif num_in(pa, r["utt"]) or (isinstance(pa, str) and norm(pa) and norm(pa) in r["utt"].lower()): ty = "other text from the request"
                else: ty = "value not in the request"
                args[ty] += 1; types.add(ty); 
                if k in SC: ex[(c, k, ty)].append((r["utt"][:150].replace("\n", " "), a, json.dumps(ga)[:80], json.dumps(pa)[:80]))
            nrow += 1
            order = ["schema default sent, value in gold differs", "value not in the request", "other text from the request", "array/object", "argument missing", "extra argument", "cut short", "too long", "case or punctuation only"]
            rows[next((o for o in order if o in types), "none")] += 1
        res[f"{c}|{k}"] = dict(rows=nrow, args=dict(args), row_first=dict(rows))
        print(f"{c:7s}{k:11s} wrong-argument rows {nrow:4d} | args", dict(args.most_common()))
random.seed(1)
for key in [("xlam", "ub", "schema default sent, value in gold differs"), ("xlam", "mb", "schema default sent, value in gold differs"), ("hermes", "ub", "other text from the request"), ("hermes", "mb", "other text from the request"), ("xlam", "ub", "other text from the request"), ("hermes", "ub", "value not in the request"), ("xlam", "ub", "value not in the request"), ("hermes", "ub", "schema default sent, value in gold differs"), ("hermes","ub","cut short"), ("hermes","ub","too long"), ("xlam","ub","cut short")]:
    L = ex[key]; print("\n##", key, len(L)); [print("   ", x) for x in random.sample(L, min(7, len(L)))]
json.dump(res, open(OUT + "/c8_wrong_values.json", "w"), indent=0)
