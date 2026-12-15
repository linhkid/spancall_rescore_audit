"""Tier 2 (SpanCall only): ID vs unseen schema vs case-toggle, re-scored row-aligned and on clean rows; tool overlap;
swap rows as a memorisation probe (ID siblings are in the training pool, unseen-schema siblings are not).
Input: out/tier2/tier2_rows.jsonl (validated: reproduces the stored Tier 2 export exactly)
Outputs: out/final/tier2_{composition,scores,unseen_minus_id,overlap,swap,para}.csv
"""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parent))
from rescore_paths import AUDIT as A
_ = A; OUT = A / "out/final"; OUT.mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in open(A / "out/tier2/tier2_rows.jsonl", encoding="utf-8")]
FILES = {("hermes", "ID"): "full_hermes_eval", ("hermes", "Unseen"): "full_hermes_test_ood_schema", ("hermes", "Case"): "full_hermes_test_ood_para",
         ("xlam", "ID"): "full_xlam_eval", ("xlam", "Unseen"): "full_xlam_test_ood_schema", ("xlam", "Case"): "full_xlam_test_ood_para"}
SC = ["ub", "mb"]
by = defaultdict(list)
for r in rows: by[r["split"]].append(r)
leak = lambda r: r["ctx_has_gold_call"]
clean = lambda r: r["kind"] != "swap" and not leak(r)
SUB = {"F all": lambda r: True, "F leaked": leak, "F not leaked": lambda r: not leak(r), "clean": clean,
       "clean natural": lambda r: clean(r) and r["kind"] == "natural",
       "clean natural scalar": lambda r: clean(r) and r["kind"] == "natural" and r["complexity"] == "normal",
       "clean scalar": lambda r: clean(r) and r["complexity"] == "normal"}
def write(name, rs):
    with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rs[0].keys())); w.writeheader(); w.writerows(rs)
comp, sc = [], []
for (c, role), sp in FILES.items():
    R = by[sp]; F = [r for r in R if r["stratum"] == "F"]; k = Counter(r["kind"] for r in F)
    comp.append({"corpus": c, "file": role, "rows": len(R), "F": len(F), "source_examples_F": len({r["root"] for r in F}), "dup_id_rows_pct": round(100*sum(r["dup_id"] for r in F)/len(F), 1),
                 "leaked_pct": round(100*sum(map(leak, F))/len(F), 1), "complex_pct": round(100*sum(r["complexity"] == "complex" for r in F)/len(F), 1),
                 **{f"kind_{x}": k[x] for x in ("natural", "shuffle", "case", "swap")}})
    for sn, f in SUB.items():
        S = [r for r in F if f(r)]
        if not S: continue
        for s in SC:
            n = len(S)
            sc.append({"corpus": c, "file": role, "subset": sn, "n": n, "system": s, "official_by_id": round(100*sum(r["sys"][s]["off_correct"] for r in S)/n, 2),
                       "official_row_aligned": round(100*sum(r["sys"][s]["correct"] for r in S)/n, 2), "committed": round(100*sum(r["sys"][s]["ok"] for r in S)/n, 2),
                       "committed_strict": round(100*sum(r["sys"][s]["ok_strict"] for r in S)/n, 2)})
write("tier2_composition.csv", comp); write("tier2_scores.csv", sc)
print("COMPOSITION"); 
for x in comp: print("  ", x)
print("\nSCORES (official by id / official row-aligned / committed / committed+strict)")
for c in ("hermes", "xlam"):
    for sn in SUB:
        for role in ("ID", "Unseen", "Case"):
            rs = [x for x in sc if x["corpus"] == c and x["subset"] == sn and x["file"] == role]
            if rs: print(f"  {c:6s} {sn:21s} {role:6s} n={rs[0]['n']:5d} " + "   ".join(f"{x['system']}: {x['official_by_id']:.1f}/{x['official_row_aligned']:.1f}/{x['committed']:.1f}/{x['committed_strict']:.1f}" for x in rs))
# unseen minus ID, two-sample cluster bootstrap
rng = np.random.default_rng(20261215); B = 10000
def boot(S, s):
    idx = {}; cl = np.array([idx.setdefault(r["root"], len(idx)) for r in S]); G = len(idx)
    v = np.bincount(cl, weights=np.array([float(r["sys"][s]["ok"]) for r in S]), minlength=G); m = np.bincount(cl, minlength=G).astype(float)
    W = rng.multinomial(G, np.full(G, 1/G), size=B).astype(float); return (W @ v) / (W @ m)
um = []
for c in ("hermes", "xlam"):
    for sn in ("F all", "clean", "clean natural", "clean natural scalar", "clean scalar"):
        a = [r for r in by[FILES[(c, "Unseen")]] if r["stratum"] == "F" and SUB[sn](r)]; b = [r for r in by[FILES[(c, "ID")]] if r["stratum"] == "F" and SUB[sn](r)]
        for s in SC:
            d = boot(a, s) - boot(b, s); p = np.mean([r["sys"][s]["ok"] for r in a]) - np.mean([r["sys"][s]["ok"] for r in b])
            um.append({"corpus": c, "subset": sn, "system": s, "n_unseen": len(a), "n_id": len(b), "diff_pp": round(100*p, 2), "lo": round(100*np.percentile(d, 2.5), 2), "hi": round(100*np.percentile(d, 97.5), 2)})
write("tier2_unseen_minus_id.csv", um)
print("\nUNSEEN minus ID, committed-only (pp, 95% cluster bootstrap)")
for x in um: print(f"  {x['corpus']:6s} {x['subset']:21s} {x['system']} {x['diff_pp']:+6.1f} [{x['lo']:+.1f}, {x['hi']:+.1f}]  n={x['n_unseen']}/{x['n_id']}")
# tool overlap (gold tools)
ov = []
for c in ("hermes", "xlam"):
    idt = {r["gold_tool"] for r in by[FILES[(c, "ID")]]}
    F = [r for r in by[FILES[(c, "Unseen")]] if r["stratum"] == "F"]
    for sn in ("F all", "clean"):
        S = [r for r in F if SUB[sn](r)]
        for lab, T in (("tool also in ID", [r for r in S if r["gold_tool"] in idt]), ("tool not in ID", [r for r in S if r["gold_tool"] not in idt])):
            for s in SC: ov.append({"corpus": c, "subset": sn, "group": lab, "n": len(T), "share_pct": round(100*len(T)/len(S), 1), "system": s, "committed": round(100*np.mean([r["sys"][s]["ok"] for r in T]), 1) if T else None})
write("tier2_overlap.csv", ov)
print("\nUNSEEN-SCHEMA rows by whether the gold tool also occurs in the ID eval file")
for x in ov: print("  ", x)
# swap rows: memorisation probe
sw = []
for (c, role), sp in FILES.items():
    S = [r for r in by[sp] if r["stratum"] == "F" and r["kind"] == "swap"]
    for lab, T in (("all", S), ("not leaked", [r for r in S if not leak(r)])):
        if not T: continue
        for s in SC:
            n = len(T); b = sum(r["sys"][s]["ok"] for r in T); w = sum(bool(r["sys"][s].get("ok_swapfix")) for r in T)
            sw.append({"corpus": c, "file": role, "rows": lab, "n": n, "system": s, "matches_benchmark_gold_pct": round(100*b/n, 1), "matches_utterance_pct": round(100*w/n, 1)})
write("tier2_swap.csv", sw)
print("\nSWAP rows: SpanCall answer matches the benchmark's (un-swapped) gold vs what the swapped utterance says")
for x in sw: print("  ", x)
# case toggles: pair each toggled row with ITS parent. Ids are not unique (a row and its shuffled copy share one), so match on context and parameter order too.
def raw(sp): return [json.loads(l) for l in open(A / f"eval_v4/{sp}.jsonl", encoding="utf-8")]
def order(x): return json.dumps([[t["name"], [q["name"] for q in (t.get("parameters") or [])]] for t in x["tools"]] + [[c["key"], c["value"]] for c in (x.get("recent_context") or [])], ensure_ascii=False)
norm = lambda u: " ".join(u.split()).casefold()
pa = []
for c in ("hermes", "xlam"):
    P = by[FILES[(c, "Case")]]; PR = raw(FILES[(c, "Case")]); idx = defaultdict(list)
    for role in ("ID", "Unseen"):
        for r, x in zip(by[FILES[(c, role)]], raw(FILES[(c, role)])): idx[r["sample_id"]].append((role, r, order(x)))
    par = Counter(); flips = {s: Counter() for s in SC}; exact = 0
    for r, x in zip(P, PR):
        assert r["sample_id"].endswith("::case")
        cand = [q for q in idx.get(r["sample_id"][:-len("::case")], []) if norm(q[1]["utterance"]) == norm(r["utterance"])]
        if not cand: par["no parent"] += 1; continue
        o = order(x); best = [q for q in cand if q[2] == o]; exact += bool(best)
        if not best: best = [q for q in cand if list(q[1]["gold_args"]) == list(r["gold_args"])] or cand   # 32 rows per corpus store an object parameter un-flattened
        role, q, _ = best[0]; par[role] += 1
        if r["stratum"] == "F":
            for s in SC: flips[s][(q["sys"][s]["ok"], r["sys"][s]["ok"])] += 1
    ch = {s: flips[s][(True, False)] + flips[s][(False, True)] for s in SC}; nF = sum(flips["ub"].values())
    print(f"\nCASE file {c}: rows={len(P)}, parents {dict(par)}, same tools and context {exact}; correctness changes on F rows: ub {ch['ub']} of {nF}, mb {ch['mb']} of {nF}")
    pa.append({"corpus": c, "rows": len(P), "n_F": nF, "changed_ub": ch["ub"], "changed_mb": ch["mb"], **{str(k): v for k, v in par.items()}})
json.dump(pa, open(OUT / "tier2_para.json", "w"), indent=1)
