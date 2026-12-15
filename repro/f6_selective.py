"""Can SpanCall's own confidence pick the rows it gets right? Clean rows only; thresholds are chosen on one corpus and tested on the other.
Clean set S1 = clean F rows. S2 = S1 + stratum-A rows that are neither r7 nor leaked (they also carry a gold call).
Outputs: out/final/selective_{auroc,transfer,insample,agreement}.csv
"""
import csv, json, sys
from pathlib import Path
import numpy as np
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parent))
from rescore_paths import AUDIT as A
_ = A; OUT = A / "out/final"; OUT.mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in open(A / "out/tier1_rows.jsonl", encoding="utf-8")]
SC = ["ub", "mb"]; LLMS = ["gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]
sys.path.insert(0, str(Path(__file__).resolve().parent)); import rescore_lib as L
cF = lambda r: r["stratum"] == "F" and r["kind"] != "swap" and not r["ctx_has_gold_call"]
S2 = lambda r: cF(r) or (r["stratum"] == "A" and r["kind"] != "r7" and not r["ctx_has_gold_call"])
SETS = {"clean F": cF, "clean F + clean A": S2, "ALL F (uncorrected)": lambda r: r["stratum"] == "F"}
def arr(R, k):
    s = [r["sys"][k] for r in R]
    d = {"hit": np.array([x["hit"] for x in s], bool), "ok": np.array([x["ok"] for x in s], bool)}
    if k in SC: d["conf"] = np.array([float(x["conf"] or 0) for x in s]); d["margin"] = np.array([float(x["margin"] or 0) for x in s]); d["gate"] = np.array([x["rs_gate"] for x in s], bool)
    else: d["tok"] = np.array([(x["tok_in"] or 0) + (x["tok_out"] or 0) for x in s], float)
    return d
def auroc(score, y):
    o = np.argsort(score, kind="mergesort"); s = score[o]; rk = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j+1] == s[i]: j += 1
        rk[i:j+1] = (i + j) / 2 + 1; i = j + 1
    r = np.empty(len(s)); r[o] = rk; n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1*(n1+1)/2) / (n1*n0) if n1 and n0 else float("nan")
D = {}
for sn, f in SETS.items():
    for c in ("hermes", "xlam"):
        R = [r for r in rows if r["corpus"] == c and f(r)]; D[(sn, c)] = (R, {k: arr(R, k) for k in SC + LLMS})
au = []
for sn in SETS:
    for c in ("hermes", "xlam"):
        R, d = D[(sn, c)]
        for k in SC:
            h = d[k]["hit"]; scal = h & ~d[k]["gate"]
            au.append({"set": sn, "corpus": c, "backbone": k, "n": len(R), "committed": int(h.sum()), "precision_pct": round(100*d[k]["ok"][h].mean(), 1), "auroc_conf": round(auroc(d[k]["conf"][h], d[k]["ok"][h]), 3), "auroc_margin": round(auroc(d[k]["margin"][h], d[k]["ok"][h]), 3),
                       "committed_scalar_tools": int(scal.sum()), "precision_scalar_pct": round(100*d[k]["ok"][scal].mean(), 1), "auroc_conf_scalar": round(auroc(d[k]["conf"][scal], d[k]["ok"][scal]), 3)})
def write(n, rs):
    with open(OUT / n, "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rs[0].keys())); w.writeheader(); w.writerows(rs)
write("selective_auroc.csv", au)
print("signal quality on committed calls"); [print("  ", x) for x in au]
TH = [0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995]
def route(d, k, l, mode, th):
    use = (~d[k]["hit"]) | (d[k]["conf"] < th)
    if mode == "router_schema": use = use | d[k]["gate"]
    acc = np.where(use, d[l]["ok"], d[k]["ok"]).astype(float); return acc, use
rng = np.random.default_rng(20261215); B = 10000
BW = {}
def ci(R, diff, key):
    if key not in BW:
        idx = {}; cl = np.array([idx.setdefault(r["root"], len(idx)) for r in R]); G = len(idx); BW[key] = (cl, G, rng.multinomial(G, np.full(G, 1/G), size=B).astype(np.float32), np.bincount(cl, minlength=G).astype(float))
    cl, G, W, m = BW[key]; st = (W @ np.bincount(cl, weights=diff, minlength=G)) / (W @ m); return np.percentile(st, [2.5, 97.5])
ins, tr = [], []
for sn in SETS:
    for mode in ("router", "router_schema"):
        for k in SC:
            for l in LLMS:
                cur = {}
                for c in ("hermes", "xlam"):
                    R, d = D[(sn, c)]
                    for th in TH:
                        acc, use = route(d, k, l, mode, th); diff = acc - d[l]["ok"]; sav = 1 - (d[l]["tok"]*use).sum()/d[l]["tok"].sum()
                        lo, hi = ci(R, diff, (sn, c))
                        cur[(c, th)] = (diff.mean(), lo, hi, use.mean(), sav)
                        ins.append({"set": sn, "mode": mode, "backbone": k, "llm": l, "corpus": c, "n": len(R), "threshold": th, "diff_pp": round(100*diff.mean(), 2), "lo": round(100*lo, 2), "hi": round(100*hi, 2), "llm_share_pct": round(100*use.mean(), 1), "token_saving_pct": round(100*sav, 1)})
                for src, dst in (("hermes", "xlam"), ("xlam", "hermes")):
                    # lowest threshold at which the router is within 1 pp of the LLM on the source corpus; else the strictest threshold
                    pick = next((th for th in TH if cur[(src, th)][0] >= -0.01), TH[-1]); x = cur[(dst, pick)]
                    tr.append({"set": sn, "mode": mode, "backbone": k, "llm": l, "chosen_on": src, "tested_on": dst, "threshold": pick, "diff_pp": round(100*x[0], 2), "lo": round(100*x[1], 2), "hi": round(100*x[2], 2), "llm_share_pct": round(100*x[3], 1), "token_saving_pct": round(100*x[4], 1)})
write("selective_insample.csv", ins); write("selective_transfer.csv", tr)
def rngs(rs, key): v = [x[key] for x in rs]; return f"{min(v):+6.1f}..{max(v):+6.1f}"
for sn in SETS:
    print(f"\n[{sn}] accuracy minus LLM-only (pp) by confidence threshold (range over six LLMs) | LLM share | token saving | #LLMs where CI is entirely below 0")
    for mode in ("router", "router_schema"):
        for k in SC:
            for c in ("hermes", "xlam"):
                print(f"  {mode} {k} {c}: " + " ; ".join(f"t={th}: {rngs(rs, 'diff_pp')} share {rs[0]['llm_share_pct']:.0f} save {np.mean([x['token_saving_pct'] for x in rs]):.0f} bad {sum(x['hi'] < 0 for x in rs)}/6" for th in (0.0, 0.9, 0.98, 0.995) for rs in [[x for x in ins if x['set'] == sn and x['mode'] == mode and x['backbone'] == k and x['corpus'] == c and x['threshold'] == th]]))
print("\nTHRESHOLD TRANSFER (chosen on one corpus to be within 1 pp of the LLM, tested on the other)")
for sn in ("clean F", "clean F + clean A"):
    for mode in ("router", "router_schema"):
        for k in SC:
            for dst in ("hermes", "xlam"):
                rs = [x for x in tr if x["set"] == sn and x["mode"] == mode and x["backbone"] == k and x["tested_on"] == dst]
                print(f"  {sn:18s} {mode:13s} {k} tested on {dst:6s} thresholds {sorted({x['threshold'] for x in rs})} diff {rngs(rs, 'diff_pp')} save {min(x['token_saving_pct'] for x in rs):.0f}..{max(x['token_saving_pct'] for x in rs):.0f}  CI below 0: {sum(x['hi'] < 0 for x in rs)}/6  CI above 0: {sum(x['lo'] > 0 for x in rs)}/6")
# agreement gate
ag = []
for sn in ("clean F", "clean F + clean A"):
    for c in ("hermes", "xlam"):
        R, d = D[(sn, c)]
        same = np.array([r["sys"]["ub"]["hit"] and r["sys"]["mb"]["hit"] and r["sys"]["ub"]["tool"] == r["sys"]["mb"]["tool"] and L._deep_equal_strict(r["sys"]["ub"]["payload"], r["sys"]["mb"]["payload"]) for r in R])
        for gate in ("agree", "agree + schema gate"):
            com = same & (~d["mb"]["gate"]) if "schema" in gate else same
            for l in LLMS:
                acc = np.where(com, d["mb"]["ok"], d[l]["ok"]).astype(float); diff = acc - d[l]["ok"]; lo, hi = ci(R, diff, (sn, c))
                ag.append({"set": sn, "corpus": c, "gate": gate, "llm": l, "n": len(R), "coverage_pct": round(100*com.mean(), 1), "precision_pct": round(100*d["mb"]["ok"][com].mean(), 1), "llm_acc_on_same_rows_pct": round(100*d[l]["ok"][com].mean(), 1), "diff_pp": round(100*diff.mean(), 2), "lo": round(100*lo, 2), "hi": round(100*hi, 2), "token_saving_pct": round(100*(d[l]["tok"]*com).sum()/d[l]["tok"].sum(), 1)})
write("selective_agreement.csv", ag)
print("\nTWO-ENCODER AGREEMENT GATE")
for sn in ("clean F", "clean F + clean A"):
    for c in ("hermes", "xlam"):
        for gate in ("agree", "agree + schema gate"):
            rs = [x for x in ag if x["set"] == sn and x["corpus"] == c and x["gate"] == gate]
            print(f"  {sn:18s} {c:6s} {gate:20s} coverage {rs[0]['coverage_pct']} precision {rs[0]['precision_pct']} | LLM on same rows {min(x['llm_acc_on_same_rows_pct'] for x in rs)}..{max(x['llm_acc_on_same_rows_pct'] for x in rs)} | diff {rngs(rs, 'diff_pp')} CI<0 {sum(x['hi'] < 0 for x in rs)}/6 CI>0 {sum(x['lo'] > 0 for x in rs)}/6 | saving {min(x['token_saving_pct'] for x in rs):.0f}..{max(x['token_saving_pct'] for x in rs):.0f}")
