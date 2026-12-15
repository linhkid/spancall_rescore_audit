"""Validation of the loading / composition used by the selective analysis.

(a) first-pass numbers from the task statement (stratum F, clean rows, swap rows)
(b) official Router / Router+Schema numbers (exact_F, fallback rate, mean tokens per turn over all 1,735 rows)
    against out/baseline_repro.json (the exact reproduction of the paper's export)
(c) the paper's refusal-sweep table (appendix tab:refusal_sweep; UltraBERT, Hermes, committed stratum-F rows)
Writes out/selective/check_load.json.   Usage: <python> -I -B 02_check_load.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sel_lib as S  # noqa: E402

rows = S.load_rows()
res = {"first_pass": {}, "official_router_repro": {}, "refusal_sweep_ub_hermes": []}

# ---------------- (a) first-pass numbers
def rate(rs, name, key):
    return round(100.0 * sum(1 for r in rs if r[name][key]) / max(len(rs), 1), 1)

for corpus in S.CORPORA:
    R = [r for r in rows if r["corpus"] == corpus]
    F = [r for r in R if r["stratum"] == "F"]
    sets = {
        "F official (correct)": (F, "correct"), "F committed-only (ok)": (F, "ok"), "F strict (ok_strict)": (F, "ok_strict"),
        "F leaked committed-only": ([r for r in F if r["leaked"]], "ok"),
        "F non-leaked committed-only": ([r for r in F if not r["leaked"]], "ok"),
        "clean F committed-only": ([r for r in F if r["clean_F"]], "ok"),
        "swap rows vs benchmark gold": ([r for r in F if r["kind"] == "swap"], "ok"),
        "swap rows vs swapped gold": ([r for r in F if r["kind"] == "swap"], "ok_swapfix"),
    }
    for label, (rs, key) in sets.items():
        llm = [rate(rs, m, key) for m in S.LLMS]
        res["first_pass"][f"{corpus} | {label}"] = {"n": len(rs), "ub": rate(rs, "ub", key), "mb": rate(rs, "mb", key),
                                                    "llm_min": min(llm), "llm_max": max(llm)}
for k, v in res["first_pass"].items():
    print(f"{k:45s} n={v['n']:5d}  ub={v['ub']:5.1f} mb={v['mb']:5.1f} llm={v['llm_min']:.1f}-{v['llm_max']:.1f}")

# ---------------- (b) official router numbers vs baseline_repro.json
base = json.load(open(S.AUDIT / "out" / "baseline_repro.json"))["tier1_headline"]
SLUG = {"gemma_nr": "google-gemma-4-26b-a4b-it-noreasoning", "gemma_r": "google-gemma-4-26b-a4b-it-reasoning",
        "gptoss_low": "openai-gpt-oss-120b-low-reasoning", "gptoss_r": "openai-gpt-oss-120b-reasoning",
        "qwen_nr": "qwen4-35b-a3b-noreasoning", "qwen_r": "qwen4-35b-a3b-reasoning"}
SCN = {"ub": "spancall_v4_ultrabert_32k", "mb": "spancall_v4_modernbert_8k"}
worst = {"exact_F": 0.0, "fallback_rate": 0.0, "tok_mean": 0.0}
ncmp = 0
for corpus in S.CORPORA:
    split = f"fair_{corpus}_eval"
    R = [r for r in rows if r["corpus"] == corpus]
    F = [r for r in R if r["stratum"] == "F"]
    vF = S.View(F, "official"); vAll = S.View(R, "official")
    for k in S.SC:
        for m in S.LLMS:
            for router, tag in (("router", "router"), ("router_schema", "router_schema")):
                b = next(x for x in base if x["split"] == split and x["system"] == f"{tag}:{SCN[k]}+{SLUG[m]}")
                use = S.use_sc_mask(vF, k, router, 0.0)
                st = S.router_stats(use, vF.sc[k]["right"], vF.llm[m]["right"], vF.llm[m]["tok"])
                useA = S.use_sc_mask(vAll, k, router, 0.0)
                tok_mean = float(vAll.llm[m]["tok"][~useA].sum() / vAll.n)
                worst["exact_F"] = max(worst["exact_F"], abs(st["acc_router"] - b["exact_F"]))
                worst["fallback_rate"] = max(worst["fallback_rate"], abs((1 - useA.mean()) - b["fallback_rate"]))
                worst["tok_mean"] = max(worst["tok_mean"], abs(tok_mean - (b["tok_in_mean"] + b["tok_out_mean"])))
                ncmp += 1
res["official_router_repro"] = {"n_compared": ncmp, "max_abs_diff": worst}
print("official router reproduction:", ncmp, "system x corpus rows; max |diff| =", worst)

# ---------------- (c) refusal sweep (paper appendix), UltraBERT Hermes, committed stratum-F rows, official mapping
F = [r for r in rows if r["corpus"] == "hermes" and r["stratum"] == "F"]
v = S.View(F, "official")
c = v.sc["ub"]
hit = c["commit"]
print("ub hermes official hits:", int(hit.sum()), "P@hit:", round(float(c["right"][hit].mean()), 4))
paper = {(0.0, 0.05): (24, 12, 12, .722), (0.0, 0.20): (115, 37, 78, .761), (0.3, 0.1): (90, 36, 54, .744), (0.5, 0.1): (149, 57, 92, .767),
         (0.5, 0.2): (178, 59, 119, .788), (0.7, 0.0): (277, 105, 172, .824), (0.8, 0.0): (387, 161, 226, .869)}
for (tc, tm), (pd_, pok, pbad, pp) in paper.items():
    keep = hit & (c["conf"] >= tc) & (c["margin"] >= tm)
    drop = hit & ~keep
    rec = {"tau_conf": tc, "tau_margin": tm, "drop": int(drop.sum()), "drop_ok": int(c["right"][drop].sum()),
           "drop_bad": int((~c["right"][drop]).sum()), "p_at_hit": round(float(c["right"][keep].mean()), 3),
           "paper": {"drop": pd_, "ok": pok, "bad": pbad, "p_at_hit": pp}}
    rec["matches_paper"] = (rec["drop"], rec["drop_ok"], rec["drop_bad"], rec["p_at_hit"]) == (pd_, pok, pbad, pp)
    res["refusal_sweep_ub_hermes"].append(rec)
    print(rec)
json.dump(res, open(S.OUT / "check_load.json", "w"), indent=1)
