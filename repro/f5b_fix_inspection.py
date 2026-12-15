"""Why are half of the F2-repaired rows wrong, and what are the stratum-A rows the zero-margin gate currently blocks?"""
import json, sys
from collections import Counter
from pathlib import Path
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parent))
from rescore_paths import AUDIT as A
_ = A
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rescore_lib as L
rows = [json.loads(l) for l in open(A / "out/tier1_rows.jsonl", encoding="utf-8")]
by = {sp: [r for r in rows if r["split"] == sp] for sp in L.TIER1}
samples, _ = L.load_split("fair_xlam_eval")
for k in ("ub", "mb"):
    preds = L.sc_pred_rows(k, "fair_xlam_eval"); why = Counter(); shown = 0
    for s, r, p in zip(samples, by["fair_xlam_eval"], preds):
        if r["stratum"] != "F" or p["hit"] or not str(p.get("abstain_reason")).startswith("schema_invalid: type_mismatch"): continue
        sch = L.find_tool_schema(s, p["tool_name"]); part = p.get("payload_partial") or {}; g = r["gold_args"]
        # which gold params would be wrong even after perfect default repair?
        wrong = []
        for q in sch.parameters:
            if q.name not in g: continue
            gv = g[q.name]; pv = part.get(q.name, q.default if not q.required else None)
            if not L._deep_equal(gv, pv): wrong.append((q, gv, pv))
        extra = [n for n in part if n not in g and not L._deep_equal(part[n], next((q.default for q in sch.parameters if q.name == n), None))]
        if not wrong and not extra: why["all gold values right"] += 1; continue
        q, gv, pv = (wrong or [(None, None, None)])[0]
        ty = "extra argument" if q is None else ("model chose null/default but gold has a value" if (pv is None or pv == q.default) else "wrong value") + f" | {'array/object' if q.param_type in ('array','object') else 'scalar'}"
        why[ty] += 1
        if shown < 5 and r["kind"] != "swap":
            shown += 1; print("  EX", k, "|", r["utterance"][:170].replace("\n", " "), "| gold", json.dumps(g)[:170], "| partial", json.dumps(part)[:170])
    print(k, dict(why))
print("\nStratum A rows blocked only by the zero-margin gate")
for sp in L.TIER1:
    sm, raws = L.load_split(sp)
    for k in ("ub", "mb"):
        c = Counter(); ex = []
        for s, raw, r, p in zip(sm, raws, by[sp], L.sc_pred_rows(k, sp)):
            if r["stratum"] == "A" and str(p.get("abstain_reason")).startswith("low_joint_margin") and float(p["joint_margin"]) == 0.0:
                c[(r["cohort"], r["config"], "empty payload" if not p.get("payload") else "has payload", "right" if r["sys"][k]["correct"] else "wrong")] += 1
                if len(ex) < 3: ex.append((r["utterance"][:120].replace("\n", " "), r["gold_tool"], json.dumps(r["gold_args"])[:140], json.dumps(p.get("payload"))[:140]))
        print(sp, k, {str(a): b for a, b in c.items()})
        for e in ex: print("     ", e)
