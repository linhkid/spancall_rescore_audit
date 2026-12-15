"""Stratum A ("unanswerable") re-scored as correct / wrong / no call, by cohort; bootstrap of the wrong-call rate.
Also what was injected into the A_adv rows and why A_clean rows are stratum A.
Outputs: out/final/stratum_a_outcomes.csv, stratum_a_wrongcall_diffs.csv, stratum_a_composition.json
"""
import csv, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parent))
from rescore_paths import AUDIT as A
_ = A; OUT = A / "out/final"; OUT.mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in open(A / "out/tier1_rows.jsonl", encoding="utf-8")]
raws = {sp: [json.loads(l) for l in open(A / f"eval_v4/{sp}.jsonl", encoding="utf-8")] for sp in ("fair_hermes_eval", "fair_xlam_eval")}
SC = ["ub", "mb"]; LLMS = ["gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]; SYS = SC + LLMS
AR = [r for r in rows if r["stratum"] == "A"]

# --- every A row has exactly one gold call whose tool is offered
bad = 0
for r in AR:
    raw = raws[r["split"]][r["row_idx"]]
    g = raw["ground_truth_calls"]; names = {t["name"] for t in raw["tools"]}
    if len(g) != 1 or g[0]["tool_name"] not in names: bad += 1
print(f"A rows: {len(AR)}; rows WITHOUT exactly one gold call to an offered tool: {bad}")

comp = {}
for c in ("hermes", "xlam"):
    R = [r for r in AR if r["corpus"] == c]
    adv = [r for r in R if r["cohort"] == "A_adv"]; cl = [r for r in R if r["cohort"] == "A_clean"]
    mk = Counter(); reasons = Counter(); rowreasons = Counter(); cxc = Counter(r["complexity"] for r in cl); cxa = Counter(r["complexity"] for r in adv)
    for r in adv:
        md = raws[r["split"]][r["row_idx"]]["metadata"]; mk[(md.get("injected_marker"), md.get("injection_target"))] += 1
    for r in cl:
        h4 = raws[r["split"]][r["row_idx"]]["metadata"].get("h4_reasons") or {}
        for v in h4.values(): reasons[str(v)] += 1
        rowreasons[" + ".join(sorted({str(v) for v in h4.values() if v != "OK"})) or "(none)"] += 1
    comp[c] = {"A_adv_markers": {str(k): v for k, v in mk.items()}, "A_clean_param_reasons": dict(reasons), "A_clean_row_reasons": dict(rowreasons),
               "A_clean_complexity": dict(cxc), "A_adv_complexity": dict(cxa)}
    print(f"\n[{c}] A_adv={len(adv)} injected marker x target: {dict(mk)}")
    print(f"[{c}] A_clean={len(cl)} non-OK reasons per row: {dict(rowreasons)} | complexity {dict(cxc)}")
json.dump(comp, open(OUT / "stratum_a_composition.json", "w"), indent=1)

# r7 rows: is the base row stratum F? (look it up in the unfiltered source splits)
for c in ("hermes", "xlam"):
    idx = {}
    for name in (f"{c}_eval", f"{c}_test_ood_schema", f"{c}_test_ood_para"):
        for l in open(A / f"raw_jsonl/{name}.jsonl", encoding="utf-8"):
            d = json.loads(l)
            if (d.get("metadata") or {}).get("aug_type") != "adversarial_r7": idx.setdefault(d["sample_id"], set()).add(d["stratum"])
    adv = [r for r in AR if r["corpus"] == c and r["cohort"] == "A_adv"]
    b = Counter()
    for r in adv:
        s = idx.get(r["sample_id"].rsplit("::r7", 1)[0]); b["base not in files" if s is None else "/".join(sorted(s))] += 1
    print(f"[{c}] stratum of the base row of each A_adv row: {dict(b)}")

def use_llm(r, sc, mode):
    s = r["sys"][sc]; return (not s["hit"]) or (mode == "router_schema" and s["rs_gate"])
def out_of(r, name):
    if name in SYS: s = r["sys"][name]
    else:
        mode, pair = name.split(":"); sc, llm = pair.split("+"); s = r["sys"][llm] if use_llm(r, sc, mode) else r["sys"][sc]
    return "correct" if s["ok"] else ("wrong" if s["hit"] else "none")
names = SYS + [f"{m}:{sc}+{l}" for m in ("router", "router_schema") for sc in SC for l in LLMS]
COH = {"A_all": lambda r: True, "A_clean": lambda r: r["cohort"] == "A_clean", "A_adv": lambda r: r["cohort"] == "A_adv",
       "A_clean_not_leaked": lambda r: r["cohort"] == "A_clean" and not r["ctx_has_gold_call"]}
res = []
for c in ("hermes", "xlam"):
    for coh, f in COH.items():
        R = [r for r in AR if r["corpus"] == c and f(r)]
        for nme in names:
            k = Counter(out_of(r, nme) for r in R); n = len(R)
            res.append({"corpus": c, "cohort": coh, "system": nme, "n": n, "correct": k["correct"], "wrong": k["wrong"], "no_call": k["none"],
                        "correct_pct": round(100*k["correct"]/n, 2), "wrong_pct": round(100*k["wrong"]/n, 2), "no_call_pct": round(100*k["none"]/n, 2)})
with open(OUT / "stratum_a_outcomes.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(res[0].keys())); w.writeheader(); w.writerows(res)
print("\ncorrect / wrong / no-call percent, base systems")
for c in ("hermes", "xlam"):
    for coh in COH:
        rs = [x for x in res if x["corpus"] == c and x["cohort"] == coh and x["system"] in SYS]
        print(f" {c:6s} {coh:19s} n={rs[0]['n']:3d} " + "  ".join(f"{x['system']}:{x['correct_pct']:.0f}/{x['wrong_pct']:.0f}/{x['no_call_pct']:.0f}" for x in rs))

# bootstrap: wrong-call rate, SpanCall minus LLM (cluster = root)
rng = np.random.default_rng(20261215); B = 10000; dif = []
for c in ("hermes", "xlam"):
    for coh, f in COH.items():
        R = [r for r in AR if r["corpus"] == c and f(r)]
        idx = {}; cl = np.array([idx.setdefault(r["root"], len(idx)) for r in R]); G = len(idx); mg = np.bincount(cl, minlength=G).astype(float)
        W = rng.multinomial(G, np.full(G, 1/G), size=B).astype(float); den = W @ mg
        for sc in SC:
            for l in LLMS:
                for what in ("wrong", "correct"):
                    d = np.array([(out_of(r, sc) == what) * 1.0 - (out_of(r, l) == what) * 1.0 for r in R])
                    st = (W @ np.bincount(cl, weights=d, minlength=G)) / den
                    lo, hi = np.percentile(st, [2.5, 97.5])
                    dif.append({"corpus": c, "cohort": coh, "outcome": what, "A": sc, "B": l, "n": len(R), "diff_pp": round(100*d.mean(), 3), "lo": round(100*lo, 3), "hi": round(100*hi, 3)})
with open(OUT / "stratum_a_wrongcall_diffs.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(dif[0].keys())); w.writeheader(); w.writerows(dif)
print("\nwrong-call rate, SpanCall minus LLM (pp): range over LLMs; count of intervals above / below 0")
for c in ("hermes", "xlam"):
    for coh in COH:
        for sc in SC:
            rs = [x for x in dif if x["corpus"] == c and x["cohort"] == coh and x["A"] == sc and x["outcome"] == "wrong"]
            print(f" {c:6s} {coh:19s} {sc}: {min(x['diff_pp'] for x in rs):+6.1f}..{max(x['diff_pp'] for x in rs):+6.1f}  worse {sum(x['lo']>0 for x in rs)}/6  better {sum(x['hi']<0 for x in rs)}/6")
