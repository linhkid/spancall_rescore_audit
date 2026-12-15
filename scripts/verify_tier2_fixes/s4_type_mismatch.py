"""Part 4: rows refused as 'schema_invalid: type_mismatch' - convert mistyped schema defaults and commit."""
import sys as _s; _s.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes"); from vlib import *  # noqa
import collections, pickle
from vlib import _deep_equal
tabs = pickle.load(open(OUT + "/tabs.pkl", "rb"))
ok = SchemaValidator._type_ok
MISSING = object()

def lit(s):
    for f in (json.loads, ast.literal_eval):
        try: return f(s)
        except Exception: pass
    return None

def base_type(p):
    t = (p.param_type or "string").lower()
    if t.startswith("["):
        for c in ("boolean", "integer", "number", "date", "array", "object", "string"):
            if c in t: return c
    return t

def convert(v, p):
    """Default value -> declared type; MISSING when impossible."""
    t = base_type(p); s = str(v).strip()
    if t == "integer":
        try:
            f = float(s.replace(",", "")); return int(f) if f.is_integer() else MISSING
        except ValueError: return MISSING
    if t == "number":
        try: return float(s.replace(",", ""))
        except ValueError: return MISSING
    if t == "boolean":
        if s.lower() in ("true", "1"): return True
        if s.lower() in ("false", "0"): return False
        return MISSING
    if t == "string": return s if not isinstance(v, (dict, list)) else json.dumps(v)
    if t in ("array", "object"):
        o = v if not isinstance(v, str) else lit(s)
        want = list if t == "array" else dict
        if isinstance(o, want): return o
        if isinstance(o, tuple) and t == "array": return list(o)
        return MISSING
    return MISSING

def simulate(p, s):
    """Return fixed payload plus bookkeeping for one refused prediction."""
    sc = find_tool_schema(s, p["tool_name"])
    pp = dict(p.get("payload_partial") or {})
    info = dict(converted=0, dropped=0, mistyped_model_value=[], default_not_in_partial=[], castfail_certain=[])
    for q in sc.parameters:
        if q.name in pp:
            v = pp[q.name]
            if ok(q, v): continue
            isdef = q.default is not None and type(v) == type(q.default) and v == q.default
            if isdef:
                c = convert(v, q)
                if c is MISSING: del pp[q.name]; info["dropped"] += 1
                else: pp[q.name] = c; info["converted"] += 1
            else: info["mistyped_model_value"].append(q.name)
        elif not q.required and q.default is not None and "." not in q.name:
            info["castfail_certain"].append(q.name)       # decoder would have written the default unless the cast failed
            if not ok(q, q.default): info["default_not_in_partial"].append(q.name)
    return pp, info, sc

def diff(gold, pred, sc):
    """Per-parameter differences after default materialisation on both sides."""
    d = []
    P = {q.name: q for q in sc.parameters}
    for k in sorted(set(gold) | set(pred)):
        q = P.get(k); df = q.default if q is not None and not q.required else None
        a, b = gold.get(k, df), pred.get(k, df)
        if a is None and b is None: continue
        if not _deep_equal(a, b):
            how = ("missing" if k not in pred and (b is None) else "extra" if k not in gold and a is None else
                   "kept/filled the default instead of the gold value" if (k not in pred or (df is not None and _deep_equal(b, df))) else
                   "gave a value where gold has the default" if (k not in gold or (df is not None and _deep_equal(a, df))) else "wrong value")
            d.append((k, how, a, b))
    return d

res = {}
for sp in ["fair_xlam_eval", "full_xlam_eval", "full_xlam_test_ood_schema", "full_xlam_test_ood_para", "fair_hermes_eval", "full_hermes_eval", "full_hermes_test_ood_schema"]:
    samples, raw = load_samples(f"{EVAL}/{sp}.jsonl")
    for b in PRED:
        P = read_jsonl(PRED[b] % sp)
        for st in ("F", "A"):
            rows = [r for r in tabs[sp] if r["stratum"] == st and str(r[b + "_reason"] or "").startswith("schema_invalid: type_mismatch")]
            right = 0; why = collections.Counter(); tools = collections.Counter(); agg = collections.Counter(); how = collections.Counter(); per = []
            kinds = collections.Counter(); blocked = collections.Counter(); cleanr = cleanok = 0; prim = collections.Counter(); okb = 0
            for r in rows:
                p = P[r["i"]]; s = samples[r["i"]]
                assert not p["hit"] and p["payload"] is None
                fx, info, sc = simulate(p, s)
                tool_ok = p["tool_name"] == r["gold_tool"]
                eq = tool_ok and payload_equal(r["gold"], fx, sc)
                right += eq; kinds[r["kind"]] += 1; cleanr += r["clean"]; cleanok += r["clean"] and eq
                agg["rows with a mistyped default in payload_partial"] += bool(info["converted"] + info["dropped"])
                agg["rows where a default was dropped"] += bool(info["dropped"])
                agg["rows with a mistyped value that is not the default"] += bool(info["mistyped_model_value"])
                agg["rows whose mistyped default is not in payload_partial (cast failure)"] += bool(info["default_not_in_partial"])
                agg["rows with a certain cast failure"] += bool(info["castfail_certain"])
                # would the real resolver commit after the repair? (known gates: cast failures, missing required, margin floor)
                mr = [q.name for q in sc.parameters if q.required and q.name not in fx and "." not in q.name]
                gate = ("cast failure" if info["castfail_certain"] else "missing required" if mr or (p["calls"] and p["calls"][0].get("missing_required")) else
                        "still mistyped" if info["mistyped_model_value"] else "margin below 0.02" if p["joint_margin"] < 0.02 else "commits")
                blocked[gate] += 1; okb += eq and gate == "commits"
                if not eq:
                    if not tool_ok: prim["wrong tool"] += 1; why["wrong tool"] += 1; continue
                    d = diff(r["gold"], fx, sc)
                    hs = {x[1] for x in d}
                    for h in hs: how[h] += 1
                    prim[f"{len(d)} wrong argument(s)"] += 1
                    per.append(dict(sid=r["sid"], tool=r["gold_tool"], reason=p["abstain_reason"], utterance=raw[r["i"]]["utterance"][:260], gold=r["gold"], fixed=fx, diff=[(k, h, str(a)[:80], str(c)[:80]) for k, h, a, c in d], cx=r["cx"], kind=r["kind"]))
                tools[r["gold_tool"]] += 1
            nF = sum(1 for r in tabs[sp] if r["stratum"] == st)
            res[f"{sp}|{b}|{st}"] = dict(refused=len(rows), stratum_rows=nF, right=right, clean=cleanr, clean_right=cleanok, agg=dict(agg), gates=dict(blocked), right_and_commits=okb, primary=dict(prim), how=dict(how), kinds=dict(kinds), wrong_rows=per)
            print(f"\n{sp} {b} {st}: refused type_mismatch {len(rows)} / {nF}; exactly right after the repair {right} ({100*right/max(1,len(rows)):.1f}%); clean {cleanr}, clean right {cleanok}; kinds {dict(kinds)}")
            print("   ", dict(agg)); print("    gate if really re-run:", dict(blocked), "| right and would commit", okb)
            print("    not right:", dict(prim), "| how (rows, may overlap):", dict(how))
            print("    top gold tools:", tools.most_common(6))
            # effect on committed-only exact, clean F
            if st == "F":
                idx = {r["i"] for r in rows}
                eqset = set()
                for r in rows:
                    fx, info, sc = simulate(P[r["i"]], samples[r["i"]])
                    if P[r["i"]]["tool_name"] == r["gold_tool"] and payload_equal(r["gold"], fx, sc): eqset.add(r["i"])
                for r in tabs[sp]: r[b + "_tm"] = r["i"] in idx; r[b + "_fix2"] = r[b + "_fix"] or r["i"] in eqset
                for lab, f in (("allF", lambda r: r["stratum"] == "F"), ("clean", lambda r: r["clean"]), ("clean_scalar", lambda r: r["clean"] and r["cx"] == "normal")):
                    sub = [r for r in tabs[sp] if f(r)]
                    print("    %-13s before %.4f  +zero-margin %.4f  +zero-margin+defaults %.4f  (n=%d)" % (lab, wstat(sub, b + "_com")[2], wstat(sub, b + "_fix")[2], wstat(sub, b + "_fix2")[2], len(sub)))
pickle.dump(tabs, open(OUT + "/tabs.pkl", "wb"))
dump("s4_type_mismatch.json", res)
