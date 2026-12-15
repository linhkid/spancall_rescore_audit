"""Exploration 4: which defaults are mistyped; what the repo caster does with them; hidden-cast-failure exposure."""
import json, sys
from collections import Counter
sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts")
import rescore_lib as L
from spancall.infer.cast import StrictTypeCaster, SchemaValidator

V = SchemaValidator(); C = StrictTypeCaster()

def coerce(default, ps):
    ok, v = C.cast_canonical(default, ps)
    if not ok and isinstance(default, str):
        ok, v = C._cast(default, ps)
    if ok and v is not None and V._type_ok(ps, v):
        return True, v
    return False, None

rows = [json.loads(l) for l in open(L.OUT / "tier1_rows.jsonl", encoding="utf-8")]
by_split = {}
for r in rows:
    by_split.setdefault(r["split"], []).append(r)
split = "fair_xlam_eval"
samples, raws = L.load_split(split)
R = by_split[split]
combos = Counter(); outcome = Counter()
for k in ("ub", "mb"):
    preds = L.sc_pred_rows(k, split)
    c = Counter()
    for i, (s, raw, r, p) in enumerate(zip(samples, raws, R, preds)):
        reason = str(p.get("abstain_reason"))
        if p["hit"] or not reason.startswith("schema_invalid: type_mismatch"):
            continue
        sch = L.find_tool_schema(s, p.get("tool_name"))
        part = p.get("payload_partial") or {}
        absent_def = [q.name for q in sch.parameters if q.name not in part and not q.required and q.default is not None]
        absent_nodef = [q.name for q in sch.parameters if q.name not in part and not q.required and q.default is None]
        absent_req = [q.name for q in sch.parameters if q.name not in part and q.required]
        c[("n_absent_opt_with_default(cast_fail)", len(absent_def))] += 1
        c[("n_absent_opt_no_default(ambiguous)", len(absent_nodef))] += 1
        c[("n_absent_required", len(absent_req))] += 1
        c[("extra_keys_not_in_schema", len([x for x in part if x not in {q.name for q in sch.parameters}]))] += 1
        for q in sch.parameters:
            if q.name in part and not V._type_ok(q, part[q.name]):
                ok, v = coerce(q.default, q)
                combos[(q.param_type, type(q.default).__name__, repr(q.default)[:30], "->", repr(v) if ok else "DROP")] += 1
                outcome[(k, q.param_type, type(q.default).__name__, "coerced" if ok else "dropped")] += 1
            if q.name not in part and not q.required and q.default is not None and not V._type_ok(q, q.default):
                outcome[(k, "absent mistyped default (cast failure)", q.param_type, type(q.default).__name__)] += 1
    print(k)
    for kk, v in sorted(c.items(), key=str):
        print("    ", kk, v)
print("--- outcome per mistyped injected default value")
for kk, v in sorted(outcome.items(), key=str):
    print("   ", kk, v)
print("--- combos (declared, default type, default repr -> coerced)")
for kk, v in sorted(combos.items(), key=lambda x: (-x[1], str(x[0])))[:120]:
    print("   ", v, kk)
# what declared types exist in all tools of the split and how many optional params have default None
tcount = Counter(); dcount = Counter()
for s in samples:
    for t in s.tools:
        for q in t.parameters:
            tcount[q.param_type] += 1
            dcount[("required" if q.required else "optional", "default None" if q.default is None else "has default",
                    "type_ok" if (q.default is None or V._type_ok(q, q.default)) else "MISTYPED")] += 1
print("param types in xlam split tools:", dict(tcount))
print("default stats:", dict(dcount))
