"""Sensitivity of the part-4 repair to its implementation, and a dump of the not-right Tier 1 rows for reading."""
import sys as _s; _s.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes"); from vlib import *  # noqa
import collections, copy, pickle
from vlib import _deep_equal
src = open("/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes/s4_type_mismatch.py").read()
exec(src[src.index("ok = SchemaValidator"):src.index("res = {}")])   # reuse convert/simulate/diff from part 4
tabs = pickle.load(open(OUT + "/tabs.pkl", "rb"))
caster = StrictTypeCaster()
def simulate_caster(p, s):
    sc = find_tool_schema(s, p["tool_name"]); pp = dict(p.get("payload_partial") or {})
    for q in sc.parameters:
        if q.name in pp and not ok(q, pp[q.name]) and q.default is not None and pp[q.name] == q.default:
            g, v = caster.cast_parameter(str(q.default), q)
            if g: pp[q.name] = v
            else: del pp[q.name]
    return pp, sc
def typed_schema(sc):
    sc = copy.deepcopy(sc)
    for q in sc.parameters:
        if q.default is not None and not ok(q, q.default):
            c = convert(q.default, q); q.default = None if c is MISSING else c
    return sc
out = {}
for sp in ("fair_xlam_eval", "full_xlam_eval", "full_xlam_test_ood_schema"):
    samples, raw = load_samples(f"{EVAL}/{sp}.jsonl")
    for b in PRED:
        P = read_jsonl(PRED[b] % sp); v = collections.Counter(); n = 0; dt = collections.Counter(); arr = 0
        for r in tabs[sp]:
            if r["stratum"] != "F" or not str(r[b + "_reason"] or "").startswith("schema_invalid: type_mismatch"): continue
            p, s = P[r["i"]], samples[r["i"]]; n += 1; t = p["tool_name"] == r["gold_tool"]
            fx, info, sc = simulate(p, s)
            a = t and payload_equal(r["gold"], fx, sc); v["convert (main)"] += a
            v["no conversion: payload_partial as stored"] += t and payload_equal(r["gold"], p["payload_partial"], sc)
            fx2, _ = simulate_caster(p, s); v["convert with StrictTypeCaster"] += t and payload_equal(r["gold"], fx2, sc)
            fx3 = {k: x for k, x in p["payload_partial"].items() if not (find_q := next((q for q in sc.parameters if q.name == k), None)) or ok(find_q, x)}
            v["always drop mistyped defaults"] += t and payload_equal(r["gold"], fx3, sc)
            v["schema defaults retyped on both sides"] += t and payload_equal(r["gold"], {k: x for k, x in fx.items()}, typed_schema(sc))
            v["strict: no schema default filling"] += t and payload_equal(r["gold"], fx, None)
            for q in sc.parameters:
                if q.name in (p["payload_partial"] or {}) and not ok(q, p["payload_partial"][q.name]): dt[(base_type(q), type(q.default).__name__, "empty" if q.default == "" else "nonempty")] += 1
        out[f"{sp}|{b}"] = dict(n=n, **v)
        print(sp, b, "refused", n, dict(v)); print("    mistyped defaults (declared type, python type, empty?):", dt.most_common(10))
dump("s4b_variants.json", out)
R = json.load(open(OUT + "/s4_type_mismatch.json"))
with open(OUT + "/s4_rows_to_read.txt", "w") as fh:
    for b in PRED:
        rows = R[f"fair_xlam_eval|{b}|F"]["wrong_rows"]
        for k, w in enumerate(rows):
            fh.write(f"[{b}{k:02d}] {w['sid']} tool={w['tool']} cx={w['cx']} reason={w['reason']}\n   U: {w['utterance']}\n   GOLD: {json.dumps(w['gold'], ensure_ascii=False)[:420]}\n   DIFF (param, how, gold, got): {w['diff']}\n")
print("rows written for reading", {b: len(R[f'fair_xlam_eval|{b}|F']['wrong_rows']) for b in PRED})
