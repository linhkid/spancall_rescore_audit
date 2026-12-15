"""Reproduce the paper's exported tables from the stored predictions + the rebuilt eval files,
using the repository's OWN scoring functions, and diff against the stored CSV exports.
Usage: python -I -B baseline_repro.py <repo_root> <eval_dir> <out_dir>
"""
import sys, json, csv, importlib.util, math
from pathlib import Path
repo, eval_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(repo))
export_script = repo / "scripts" / "eval" / "export_v4_results.py"  # where it lives since the Dec 15 refactor
if not export_script.exists(): export_script = repo / "scripts" / "export_v4_results.py"
spec = importlib.util.spec_from_file_location("export_v4_results", export_script)
ex = importlib.util.module_from_spec(spec); spec.loader.exec_module(ex)
from spancall.eval.hybrid_fill import merge_router_schema
from spancall.eval.llm_parity import (load_samples, merge_with_fallback,
                                      score_predictions, slice_by_complexity)

results = repo / "results" / "v4_eval"
manifest = json.loads((eval_dir / "manifest.json").read_text())
sc_models = [("spancall_v4_modernbert_8k", results / "spancall_v4_modernbert_8k"),
             ("spancall_v4_ultrabert_32k", results / "spancall_v4_ultrabert_32k")]
llm_slugs = sorted(p.name for p in (results / "llm").iterdir() if p.is_dir())
print("LLM slugs:", llm_slugs)

head = []; cx = []
for sp in ex.TIER1_SPLITS:
    samples, raw_rows = load_samples(eval_dir / manifest["splits"][sp]["filename"])
    ids = [s.sample_id for s in samples]
    cx_slices = slice_by_complexity(raw_rows, ids)
    by_id = {s.sample_id: s for s in samples}
    systems = []; sc = {}
    for lbl, d in sc_models:
        p = ex._load_preds_by_id(d / f"preds_{sp}_twostep.jsonl", is_lean=True)
        systems.append((lbl, p, None)); sc[lbl] = p
    for slug in llm_slugs:
        lp = ex._load_preds_by_id(results / "llm" / slug / f"{sp}_preds.jsonl", is_lean=False)
        systems.append((f"llm:{slug}", lp, 1.0))
        for lbl, _ in sc_models:
            merged, n_fb = merge_with_fallback(sc[lbl], lp, ids)
            systems.append((f"router:{lbl}+{slug}", merged, n_fb / max(len(ids), 1)))
            rs = merge_router_schema(samples, sc[lbl], lp)
            n_rs = sum(1 for sid in ids if (rs.get(sid) or {}).get("routed_from") in ("router_schema_complex", "lean_abstain"))
            systems.append((f"router_schema:{lbl}+{slug}", rs, n_rs / max(len(ids), 1)))
    for name, preds, fb in systems:
        m = score_predictions(samples, preds, ids=ids)
        head.append(ex._extract_headline_row(sp, name, m, preds, ids, fallback_rate=fb))
        for cname in ("normal", "complex"):
            cids = cx_slices.get(cname) or []
            if not cids: continue
            cm = score_predictions([by_id[i] for i in cids], preds, ids=cids)
            cf = (cm.get("metrics_by_stratum") or {}).get("F", {})
            cx.append({"split": sp, "complexity": cname, "system": name, "n_total": len(cids), "n_F": int(cf.get("n") or 0),
                       "exact_F": float(cf.get("exact_payload_match") or 0.0), "tool_acc_F": float(cf.get("tool_accuracy") or 0.0),
                       "hit_F": float(cf.get("hit_rate") or 0.0), "param_F1": float(cf.get("param_f1") or 0.0)})

tier2 = []
for sp in ex.TIER2_SPLITS:
    if sp not in manifest["splits"]: continue
    samples = None
    for lbl, d in sc_models:
        pth = d / f"preds_{sp}_twostep.jsonl"
        if not pth.is_file(): continue
        if samples is None:
            samples, _ = load_samples(eval_dir / manifest["splits"][sp]["filename"]); ids = [s.sample_id for s in samples]
        p = ex._load_preds_by_id(pth, is_lean=True)
        m = score_predictions(samples, p, ids=ids)
        tier2.append(ex._extract_headline_row(sp, lbl, m, p, ids))

def diff(mine, stored_csv, keys, numeric):
    stored = list(csv.DictReader(open(stored_csv)))
    sidx = {tuple(r[k] for k in keys): r for r in stored}
    worst = {c: 0.0 for c in numeric}; n = 0; missing = 0; bad = []
    for r in mine:
        s = sidx.get(tuple(str(r[k]) for k in keys))
        if s is None: missing += 1; continue
        n += 1
        for c in numeric:
            if s.get(c) in (None, ""): continue
            d = abs(float(r[c]) - float(s[c]))
            if d > worst[c]: worst[c] = d
            if d > 1e-9: bad.append((tuple(r[k] for k in keys), c, r[c], s[c]))
    return n, missing, len(stored), worst, bad

tables = repo / "results" / "v4_eval" / "export" / "tables"
num_head = ["n_total","n_F","exact_F","tool_acc_F","hit_F","prec_at_hit_F","n_correct_params","n_gt_params","n_pred_params","param_F1","false_hit_A","exact_all","call_set","lat_ms_mean","tok_in_mean","tok_out_mean","n_errors"]
for label, mine, f, keys, numeric in [
    ("Tier-1 headline", head, tables / "fair_headline.csv", ("split","system"), num_head),
    ("Tier-1 complexity", cx, tables / "fair_complexity.csv", ("split","complexity","system"), ["n_total","n_F","exact_F","tool_acc_F","hit_F","param_F1"]),
    ("Tier-2 OOD", tier2, tables / "full_ood_generalization.csv", ("split","system"), [c for c in num_head if c not in ("tok_in_mean","tok_out_mean","n_errors")]),
]:
    n, missing, n_stored, worst, bad = diff(mine, f, keys, numeric)
    print(f"\n== {label}: compared {n} rows (mine={len(mine)}, stored={n_stored}, no-match={missing})")
    print("   max |diff| per column:", {k: (round(v, 10)) for k, v in worst.items()})
    print("   cells differing by >1e-9:", len(bad))
    for b in bad[:12]: print("     ", b)

out_dir.mkdir(parents=True, exist_ok=True)
json.dump({"tier1_headline": head, "tier1_complexity": cx, "tier2": tier2}, open(out_dir / "baseline_repro.json", "w"), indent=1)
print("\nwrote", out_dir / "baseline_repro.json")
