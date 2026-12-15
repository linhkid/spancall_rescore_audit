"""Exploration 3: schema_invalid type_mismatch rows (F2 candidates)."""
import json, sys
from collections import Counter
sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts")
import rescore_lib as L
from spancall.infer.cast import StrictTypeCaster, SchemaValidator

V = SchemaValidator()
rows = [json.loads(l) for l in open(L.OUT / "tier1_rows.jsonl", encoding="utf-8")]
by_split = {}
for r in rows:
    by_split.setdefault(r["split"], []).append(r)
for split in L.TIER1:
    samples, raws = L.load_split(split)
    R = by_split[split]
    for k in ("ub", "mb"):
        preds = L.sc_pred_rows(k, split)
        c = Counter()
        shown = 0
        for i, (s, raw, r, p) in enumerate(zip(samples, raws, R, preds)):
            reason = str(p.get("abstain_reason"))
            if p["hit"] or not reason.startswith("schema_invalid: type_mismatch"):
                continue
            pname = reason.split("type_mismatch:", 1)[1]
            sch = L.find_tool_schema(s, p.get("tool_name"))
            part = p.get("payload_partial") or {}
            ps = next((q for q in sch.parameters if q.name == pname), None)
            c[("has_object_paths", bool(sch.object_paths))] += 1
            c[("payload_is_None", p.get("payload") is None)] += 1
            if ps is None:
                c["param_not_in_schema"] += 1
                continue
            val = part.get(pname, "<ABSENT>")
            is_default = (pname in part) and (type(val) == type(ps.default)) and (val == ps.default)
            c[("offending==default", is_default)] += 1
            c[("required", ps.required)] += 1
            c[("declared", ps.param_type, "valtype", type(val).__name__, "isdefault", is_default)] += 1
            ok, rs = V.validate(dict(part), sch)
            c[("revalidate_reproduces_reason", (not ok) and ("schema_invalid: %s" % rs) == reason)] += 1
            # count how many mismatching params
            bad = [q.name for q in sch.parameters if q.name in part and not V._type_ok(q, part[q.name])]
            c[("n_bad_params", len(bad))] += 1
            bad_nondefault = [n for n in bad if not (part[n] == next(q for q in sch.parameters if q.name == n).default)]
            c[("n_bad_nondefault", len(bad_nondefault))] += 1
            c[("margin>=0.02", p["joint_margin"] >= 0.02, "margin==0", p["joint_margin"] == 0)] += 1
            if shown < 14:
                shown += 1
                print("  EX", split, k, r["stratum"], r["kind"], "| reason", reason, "| declared", ps.param_type, "req", ps.required, "default", repr(ps.default), "enum", ps.enum,
                      "| partial", json.dumps(part, ensure_ascii=False)[:160], "| gold", json.dumps(r["gold_args"], ensure_ascii=False)[:160], "| margin", round(p["joint_margin"], 4))
        print(split, k)
        for kk, v in sorted(c.items(), key=str):
            print("    ", kk, v)
