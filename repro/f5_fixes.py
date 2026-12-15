"""What-if: deterministic post-processing fixes, simulated offline from the stored predictions.
F1  zero-margin gate: commit rows refused only because joint_margin == 0 (no runner-up assignment), with their retained payload.
F2  mistyped schema defaults: rows refused with schema_invalid type_mismatch where EVERY mistyped value is an injected schema default;
    coerce the default to the declared type with the repo's caster, drop it if it cannot be coerced, re-validate with the repo's validator.
    Commits only if the stored joint margin passes the 0.02 gate (or is exactly 0 when combined with F1).
F3  ceiling only: refused for missing required numeric parameter(s) whose gold value is >= 1000 while every other gold value is already right.
Outputs: out/final/fixes.csv, fixes_router.csv, fixes_f2_detail.json
"""
import csv, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parent))
from rescore_paths import AUDIT as A
_ = A; OUT = A / "out/final"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rescore_lib as L
from spancall.infer.cast import StrictTypeCaster, SchemaValidator
V, C = SchemaValidator(), StrictTypeCaster()
SC = ["ub", "mb"]; LLMS = ["gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]
rows = [json.loads(l) for l in open(A / "out/tier1_rows.jsonl", encoding="utf-8")]
by = {sp: [r for r in rows if r["split"] == sp] for sp in L.TIER1}
clean = lambda r: r["stratum"] == "F" and r["kind"] != "swap" and not r["ctx_has_gold_call"]

def coerce(d, ps):
    ok, v = C.cast_canonical(d, ps)
    if (not ok or v is None or not V._type_ok(ps, v)) and isinstance(d, str): ok, v = C._cast(d, ps)
    return (True, v) if ok and v is not None and V._type_ok(ps, v) else (False, None)

def get_path(d, path):
    if isinstance(d, dict) and path in d: return True, d[path]
    ps = path.split(".")
    for i in range(1, len(ps)):
        h, t = ".".join(ps[:i]), ".".join(ps[i:])
        if isinstance(d, dict) and h in d:
            ok, v = get_path(d[h], t)
            if ok: return True, v
    return False, None

f2stat = Counter()
for sp in L.TIER1:
    samples, _ = L.load_split(sp)
    for k in SC:
        preds = L.sc_pred_rows(k, sp)
        for s, r, p in zip(samples, by[sp], preds):
            rec = r["sys"][k]; reason = str(p.get("abstain_reason") or "")
            rec["f1"] = rec["f2m"] = rec["f2z"] = False; rec["f3"] = False; rec["f2_ok"] = False
            if p["hit"]: continue
            if reason.startswith("low_joint_margin") and float(p["joint_margin"]) == 0.0 and isinstance(p.get("payload"), dict): rec["f1"] = True
            if reason.startswith("schema_invalid: type_mismatch"):
                f2stat[(sp, k, "rows with type_mismatch")] += 1
                sch = L.find_tool_schema(s, p["tool_name"]); part = dict(p.get("payload_partial") or {})
                if sch is None or sch.object_paths: f2stat[(sp, k, "skipped: nested schema")] += 1; continue
                bad = [q for q in sch.parameters if q.name in part and not V._type_ok(q, part[q.name])]
                absent_bad_default = [q for q in sch.parameters if q.name not in part and not q.required and q.default is not None and not V._type_ok(q, q.default)]
                if any(not (q.default is not None and type(part[q.name]) is type(q.default) and part[q.name] == q.default) for q in bad):
                    f2stat[(sp, k, "not repairable: a mistyped value is not a default")] += 1; continue
                for q in bad:
                    ok, v = coerce(q.default, q)
                    if ok: part[q.name] = v
                    else: part.pop(q.name)
                # validate with the same (repaired) defaults, so the validator does not re-inject mistyped ones
                import copy
                sch2 = copy.deepcopy(sch)
                for q in sch2.parameters:
                    if q.default is not None and not V._type_ok(q, q.default):
                        ok, v = coerce(q.default, q); q.default = v if ok else None
                ok, why = V.validate(part, sch2)
                if not ok: f2stat[(sp, k, f"still invalid after repair: {why.split(':')[0]}")] += 1; continue
                if absent_bad_default: f2stat[(sp, k, "repaired, but an optional value had been dropped earlier (cast failure may remain)")] += 1
                m = float(p["joint_margin"])
                rec["f2_ok"] = bool(p["tool_name"] == r["gold_tool"] and L.payload_equal(r["gold_args"], part, L.gt_schema_of(s)))
                if m >= 0.02: rec["f2m"] = True; f2stat[(sp, k, "repaired, passes margin gate")] += 1
                elif m == 0.0: rec["f2z"] = True; f2stat[(sp, k, "repaired, margin exactly 0")] += 1
                else: f2stat[(sp, k, "repaired, but margin gate still refuses")] += 1
            if reason.startswith("schema_invalid: missing_required:") and r["stratum"] == "F":
                miss = reason.split("missing_required:", 1)[1].split(","); g = r["gold_args"]; part = p.get("payload_partial") or {}
                vals = [get_path(g, m) for m in miss]
                big = all(ok and isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) >= 1000 for ok, v in vals)
                if big and p["tool_name"] == r["gold_tool"]:
                    gg = {a: b for a, b in g.items() if a not in miss}
                    if all(a in part and L._deep_equal(b, part[a]) for a, b in gg.items()): rec["f3"] = True
print("F2 bookkeeping:"); [print("  ", k, v) for k, v in sorted(f2stat.items())]
json.dump({str(k): v for k, v in f2stat.items()}, open(OUT / "fixes_f2_detail.json", "w"), indent=1)

def state(rec, scen):
    """-> (hit, ok) under a scenario"""
    if rec["hit"]: return True, rec["ok"]
    if scen in ("F1", "F1+F2") and rec["f1"]: return True, rec["correct"]
    if scen in ("F2", "F1+F2") and rec["f2m"]: return True, rec["f2_ok"]
    if scen == "F1+F2" and rec["f2z"]: return True, rec["f2_ok"]
    return False, False
SUB = {"F all": lambda r: r["stratum"] == "F", "F clean": clean, "A all": lambda r: r["stratum"] == "A"}
out = []
for c in ("hermes", "xlam"):
    for sn, f in SUB.items():
        R = [r for r in rows if r["corpus"] == c and f(r)]; n = len(R)
        for k in SC:
            for scen in ("as stored", "F1", "F2", "F1+F2"):
                st = [state(r["sys"][k], scen) for r in R]; h = sum(a for a, _ in st); o = sum(b for _, b in st)
                h0 = sum(r["sys"][k]["hit"] for r in R); o0 = sum(r["sys"][k]["ok"] for r in R)
                out.append({"corpus": c, "subset": sn, "n": n, "backbone": k, "scenario": scen, "commit_pct": round(100*h/n, 2), "exact_pct": round(100*o/n, 2), "precision_pct": round(100*o/max(h, 1), 2),
                            "new_commits": h-h0, "new_correct": o-o0, "new_wrong": (h-h0)-(o-o0)})
            f3 = sum(r["sys"][k]["f3"] for r in R)
            out.append({"corpus": c, "subset": sn, "n": n, "backbone": k, "scenario": "F3 ceiling (extra)", "commit_pct": "", "exact_pct": round(100*f3/n, 2), "precision_pct": "", "new_commits": f3, "new_correct": f3, "new_wrong": ""})
with open(OUT / "fixes.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print("\nscenario table (commit% / exact% / precision%; new commits = correct + wrong)")
for x in out:
    print(f"  {x['corpus']:6s} {x['subset']:7s} n={x['n']:4d} {x['backbone']} {x['scenario']:18s} commit {x['commit_pct']!s:>6} exact {x['exact_pct']!s:>6} prec {x['precision_pct']!s:>6} | new {x['new_commits']} = {x['new_correct']} right + {x['new_wrong']} wrong")
# routers on clean rows
rt = []
for c in ("hermes", "xlam"):
    R = [r for r in rows if r["corpus"] == c and clean(r)]; n = len(R)
    for mode in ("router", "router_schema"):
        for k in SC:
            for l in LLMS:
                for scen in ("as stored", "F1+F2"):
                    acc = tok = full = u = 0
                    for r in R:
                        h, o = state(r["sys"][k], scen); t = (r["sys"][l]["tok_in"] or 0) + (r["sys"][l]["tok_out"] or 0); full += t
                        if (not h) or (mode == "router_schema" and r["sys"][k]["rs_gate"]): acc += r["sys"][l]["ok"]; tok += t; u += 1
                        else: acc += o
                    rt.append({"corpus": c, "n": n, "mode": mode, "backbone": k, "llm": l, "scenario": scen, "acc_pct": round(100*acc/n, 2), "llm_pct": round(100*sum(r["sys"][l]["ok"] for r in R)/n, 2), "llm_share_pct": round(100*u/n, 2), "token_saving_pct": round(100*(1-tok/full), 2)})
with open(OUT / "fixes_router.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rt[0].keys())); w.writeheader(); w.writerows(rt)
print("\nrouters on clean rows: accuracy minus LLM-only (pp), LLM share, token saving; range over six LLMs")
for c in ("hermes", "xlam"):
    for mode in ("router", "router_schema"):
        for k in SC:
            for scen in ("as stored", "F1+F2"):
                rs = [x for x in rt if x["corpus"] == c and x["mode"] == mode and x["backbone"] == k and x["scenario"] == scen]
                d = [x["acc_pct"]-x["llm_pct"] for x in rs]
                print(f"  {c:6s} {mode:13s} {k} {scen:9s} diff {min(d):+6.1f}..{max(d):+6.1f}  llm share {rs[0]['llm_share_pct']:.1f}  saving {min(x['token_saving_pct'] for x in rs):.1f}..{max(x['token_saving_pct'] for x in rs):.1f}")
