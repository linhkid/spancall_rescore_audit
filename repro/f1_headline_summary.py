"""Summarise the corrected headline: levels, paired cluster-bootstrap differences, and router token economics.
Inputs: out/headline/bootstrap_diffs.csv (10,000 resamples, cluster = source example), out/tier1_rows.jsonl
Outputs: out/final/headline_diffs_D1_D3.csv, out/final/router_economics.csv
"""
import csv, json, sys
from pathlib import Path
import numpy as np
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parent))
from rescore_paths import AUDIT as A
_ = A
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hl_common as H
OUT = A / "out" / "final"; OUT.mkdir(parents=True, exist_ok=True); 

rows = [r for r in csv.DictReader(open(A / "out/headline/bootstrap_diffs.csv"))]
keep = [r for r in rows if r["variant"] == "all_rows" and r["scheme"] == "root" and r["definition"] in ("D0", "D1", "D3")]
with open(OUT / "headline_diffs_D1_D3.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(keep[0].keys())); w.writeheader(); w.writerows(keep)

def rng(fam, A_prefix, D, corpus):
    rs = [r for r in keep if r["family"] == fam and r["definition"] == D and r["corpus"] == corpus and r["A"].startswith(A_prefix)]
    return rs
print("Differences vs each LLM (pp), cluster bootstrap 95% CI; range over the six LLM configs")
for fam, prefs in (("spancall_minus_llm", ("ub", "mb")), ("router_minus_llm", ("router:ub", "router:mb")), ("router_schema_minus_llm", ("router_schema:ub", "router_schema:mb"))):
    for pf in prefs:
        for D in ("D0", "D1", "D3"):
            line = []
            for c in ("hermes", "xlam", "macro"):
                rs = rng(fam, pf, D, c)
                d = [float(r["diff_pp"]) for r in rs]; lo = [float(r["ci_lo_pp"]) for r in rs]; hi = [float(r["ci_hi_pp"]) for r in rs]
                pos = sum(1 for l in lo if l > 0); neg = sum(1 for h in hi if h < 0)
                line.append(f"{c}: {min(d):+5.1f}..{max(d):+5.1f} (sig+ {pos}/6, sig- {neg}/6)")
            print(f"  {pf:17s} {D}: " + " | ".join(line))
print()
# detailed for R+S and D3
print("Router+Schema minus LLM on CLEAN rows (D3), per LLM")
for pf in ("router_schema:ub", "router_schema:mb"):
    for c in ("hermes", "xlam", "macro"):
        for r in rng("router_schema_minus_llm", pf, "D3", c):
            print(f"   {r['A']:32s} {c:6s} {float(r['diff_pp']):+6.2f} [{float(r['ci_lo_pp']):+6.2f}, {float(r['ci_hi_pp']):+6.2f}] p={float(r['p_two_sided']):.4f}")

# ---- economics
C, _ = H.load_corpora()
econ = []
for mode in ("router", "router_schema"):
    for sc in H.SC:
        for llm in H.LLMS:
            per = {}
            for subset in ("all_F", "clean_F"):
                vals = []
                for c, K in C.items():
                    m = np.ones(K.n, bool) if subset == "all_F" else K.clean
                    u = K.use_llm(sc, mode)
                    tok = K.f[llm]["tok_in"] + K.f[llm]["tok_out"]
                    full = tok[m].mean(); used = (tok * u)[m].mean()
                    D = "D1" if subset == "all_F" else "D3"
                    acc = K.sys_flag(f"{mode}:{sc}+{llm}", D)[m].mean(); acc_l = K.base_flag(llm, D)[m].mean()
                    econ.append({"mode": mode, "backbone": sc, "llm": llm, "subset": subset, "corpus": c, "n": int(m.sum()),
                                 "llm_share_pct": 100 * u[m].mean(), "tokens_llm_only": full, "tokens_router": used, "token_saving_pct": 100 * (1 - used / full),
                                 "acc_router_pct": 100 * acc, "acc_llm_pct": 100 * acc_l, "acc_diff_pp": 100 * (acc - acc_l)})
                    vals.append(econ[-1])
                econ.append({"mode": mode, "backbone": sc, "llm": llm, "subset": subset, "corpus": "macro", "n": "",
                             **{k: float(np.mean([v[k] for v in vals])) for k in ("llm_share_pct", "tokens_llm_only", "tokens_router", "token_saving_pct", "acc_router_pct", "acc_llm_pct", "acc_diff_pp")}})
with open(OUT / "router_economics.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(econ[0].keys())); w.writeheader()
    for r in econ: w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
print("\nRouter economics (range over six LLMs): share of rows sent to LLM, token saving, accuracy minus LLM-only")
for mode in ("router", "router_schema"):
    for sc in H.SC:
        for subset in ("all_F", "clean_F"):
            for c in ("hermes", "xlam", "macro"):
                rs = [r for r in econ if r["mode"] == mode and r["backbone"] == sc and r["subset"] == subset and r["corpus"] == c]
                f = lambda k: f"{min(r[k] for r in rs):5.1f}..{max(r[k] for r in rs):5.1f}"
                print(f"  {mode:13s} {sc} {subset:7s} {c:6s} llm_share {f('llm_share_pct')}  saving {f('token_saving_pct')}  acc_diff {f('acc_diff_pp')}")
