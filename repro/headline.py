"""Corrected Tier 1 headline table (stratum F) for 8 base systems + 24 router compositions,
per corpus and macro, under D0..D4, plus the three-outcome view (D1, D3) and swap-row outcomes.

Inputs : out/tier1_rows.jsonl, out/baseline_repro.json (only to check D0 against the reproduced export)
Outputs: out/headline/headline_long.csv, headline_wide.csv, headline_wide_first_of_id.csv,
         d0_export_check.csv, three_outcomes.csv, swap_rows_outcomes.csv, subset_counts.csv,
         first_of_id_effect.csv
Usage  : <python> -I -B 10_headline.py
"""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hl_common as H

C, rows = H.load_corpora()
SYSTEMS = H.all_systems()
# supplementary definition (not one of the five fixed ones): clean F rows + strict strings
EXTRA = {"D3_strict": ("ok_strict", "clean")}


def flag_for(K, system, D):
    if D in H.DEFS:
        return K.sys_flag(system, D)
    key, _ = EXTRA[D]
    if ":" not in system:
        return K.f[system][key]
    mode, pair = system.split(":"); sc, llm = pair.split("+")
    u = K.use_llm(sc, mode)
    return np.where(u, K.f[llm][key], K.f[sc][key])


def mask_for(K, D):
    if D in H.DEFS:
        return K.mask(D)
    return K.clean.copy()


def write_csv(path, rows_, fields):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows_:
            w.writerow(r)
    print("wrote", path, len(rows_), "rows")


# ----------------------------------------------------------------------------- subset counts
sub = []
for c, K in C.items():
    for name, m in (("F all", np.ones(K.n, bool)), ("F swap", K.swap), ("F leaked", K.leaked), ("F non-leaked", ~K.leaked),
                    ("F clean (not swap, not leaked)", K.clean), ("F leaked or swap (removed by D3)", ~K.clean)):
        sub.append({"corpus": c, "subset": name, "n_rows": int(m.sum()), "n_rows_first_of_id": int((m & K.first).sum()),
                    "n_roots": int(len(set(K.root[m].tolist())))})
write_csv(H.OUT / "subset_counts.csv", sub, ["corpus", "subset", "n_rows", "n_rows_first_of_id", "n_roots"])

# ----------------------------------------------------------------------------- headline
ALLD = H.DEFS + list(EXTRA)
long_rows = []
val = {}   # (variant, system, corpus, D) -> (k, n, pct)
for variant in ("all_rows", "first_of_id"):
    for system in SYSTEMS:
        for D in ALLD:
            pcts = []
            for c, K in C.items():
                m = mask_for(K, D)
                if variant == "first_of_id":
                    m = m & K.first
                fl = flag_for(K, system, D)
                k = int(fl[m].sum()); n = int(m.sum()); pct = 100.0 * k / n
                val[(variant, system, c, D)] = (k, n, pct)
                pcts.append(pct)
                long_rows.append({"variant": variant, "system": system, "system_type": H.sys_type(system), "corpus": c,
                                  "definition": D, "k_correct": k, "n": n, "pct": round(pct, 4)})
            macro = float(np.mean(pcts))
            val[(variant, system, "macro", D)] = (None, None, macro)
            long_rows.append({"variant": variant, "system": system, "system_type": H.sys_type(system), "corpus": "macro",
                              "definition": D, "k_correct": "", "n": "", "pct": round(macro, 4)})
write_csv(H.OUT / "headline_long.csv", long_rows, ["variant", "system", "system_type", "corpus", "definition", "k_correct", "n", "pct"])

for variant, fname in (("all_rows", "headline_wide.csv"), ("first_of_id", "headline_wide_first_of_id.csv")):
    wide = []
    for system in SYSTEMS:
        r = {"system": system, "system_type": H.sys_type(system)}
        for c in H.CORPORA + ["macro"]:
            for D in ALLD:
                k, n, pct = val[(variant, system, c, D)]
                r[f"{c}_{D}_pct"] = round(pct, 2)
                if c != "macro":
                    r[f"{c}_{D}_k"] = k; r[f"{c}_{D}_n"] = n
        wide.append(r)
    fields = ["system", "system_type"] + [f"{c}_{D}_pct" for c in H.CORPORA + ["macro"] for D in ALLD] + \
             [f"{c}_{D}_{x}" for c in H.CORPORA for D in ALLD for x in ("k", "n")]
    write_csv(H.OUT / fname, wide, fields)

# first_of_id effect: max abs change in pct per definition
eff = []
for D in ALLD:
    for c in H.CORPORA + ["macro"]:
        d = [(abs(val[("first_of_id", s, c, D)][2] - val[("all_rows", s, c, D)][2]), s) for s in SYSTEMS]
        mx = max(d)
        eff.append({"definition": D, "corpus": c, "max_abs_change_pp": round(mx[0], 4), "system_with_max_change": mx[1],
                    "mean_abs_change_pp": round(float(np.mean([x[0] for x in d])), 4)})
write_csv(H.OUT / "first_of_id_effect.csv", eff, ["definition", "corpus", "max_abs_change_pp", "system_with_max_change", "mean_abs_change_pp"])

# ----------------------------------------------------------------------------- D0 vs the reproduced export
# The export maps SpanCall predictions by sample_id (last row wins); D0 here uses each row's own prediction.
base = json.load(open(H.AUDIT / "out" / "baseline_repro.json"))["tier1_headline"]
SLUG = {"ub": "spancall_v4_ultrabert_32k", "mb": "spancall_v4_modernbert_8k",
        "gemma_nr": "google-gemma-4-26b-a4b-it-noreasoning", "gemma_r": "google-gemma-4-26b-a4b-it-reasoning",
        "gptoss_low": "openai-gpt-oss-120b-low-reasoning", "gptoss_r": "openai-gpt-oss-120b-reasoning",
        "qwen_nr": "qwen4-35b-a3b-noreasoning", "qwen_r": "qwen4-35b-a3b-reasoning"}


def export_name(system):
    if system in H.SC:
        return SLUG[system]
    if system in H.LLMS:
        return "llm:" + SLUG[system]
    mode, pair = system.split(":"); sc, llm = pair.split("+")
    return f"{mode}:{SLUG[sc]}+{SLUG[llm]}"


def off_flag(K, system):
    """Official composition exactly as the export does it (by-id SpanCall mapping: off_* fields)."""
    if system in H.SC:
        return K.f[system]["off_correct"]
    if system in H.LLMS:
        return K.f[system]["correct"]
    mode, pair = system.split(":"); sc, llm = pair.split("+")
    u = ~K.f[sc]["off_hit"]
    if mode == "router_schema":
        u = u | K.f[sc]["off_rs_gate"]
    return np.where(u, K.f[llm]["correct"], K.f[sc]["off_correct"])


chk = []
worst = 0.0
for system in SYSTEMS:
    for c, K in C.items():
        b = next(r for r in base if r["split"] == f"fair_{c}_eval" and r["system"] == export_name(system))
        k_off = int(off_flag(K, system).sum()); k_row = int(K.sys_flag(system, "D0").sum())
        d = abs(k_off / K.n - float(b["exact_F"])); worst = max(worst, d)
        chk.append({"system": system, "corpus": c, "n_F": K.n, "export_exact_F": round(float(b["exact_F"]), 6),
                    "k_official_by_id": k_off, "official_by_id_pct": round(100 * k_off / K.n, 4),
                    "abs_diff_vs_export": f"{d:.2e}", "k_D0_row_aligned": k_row, "D0_row_aligned_pct": round(100 * k_row / K.n, 4),
                    "rows_changed_by_row_alignment": k_row - k_off})
write_csv(H.OUT / "d0_export_check.csv", chk,
          ["system", "corpus", "n_F", "export_exact_F", "k_official_by_id", "official_by_id_pct", "abs_diff_vs_export",
           "k_D0_row_aligned", "D0_row_aligned_pct", "rows_changed_by_row_alignment"])
print("D0 check: max |official_by_id - export exact_F| over", len(chk), "system x corpus cells =", f"{worst:.3e}")
print("   cells where row alignment changes the D0 count:", sum(1 for r in chk if r["rows_changed_by_row_alignment"] != 0),
      "| max |change| in rows:", max(abs(r["rows_changed_by_row_alignment"]) for r in chk))

# ----------------------------------------------------------------------------- three outcomes (D1 all F rows, D3 clean F rows)
three = []
for variant in ("all_rows", "first_of_id"):
    for D in ("D1", "D3"):
        for system in SYSTEMS:
            acc = {"correct": [], "wrong": [], "none": []}
            for c, K in C.items():
                m = K.mask(D)
                if variant == "first_of_id":
                    m = m & K.first
                ok = K.sys_flag(system, D)[m]; hit = K.sys_hit(system)[m]
                assert not (ok & ~hit).any()
                n = int(m.sum()); kc = int(ok.sum()); kw = int((hit & ~ok).sum()); kn = int((~hit).sum())
                assert kc + kw + kn == n
                three.append({"variant": variant, "definition": D, "system": system, "system_type": H.sys_type(system), "corpus": c, "n": n,
                              "correct_call": kc, "wrong_call": kw, "no_call": kn,
                              "correct_call_pct": round(100 * kc / n, 4), "wrong_call_pct": round(100 * kw / n, 4), "no_call_pct": round(100 * kn / n, 4),
                              "precision_when_called_pct": round(100 * kc / max(kc + kw, 1), 4)})
                acc["correct"].append(100 * kc / n); acc["wrong"].append(100 * kw / n); acc["none"].append(100 * kn / n)
            three.append({"variant": variant, "definition": D, "system": system, "system_type": H.sys_type(system), "corpus": "macro", "n": "",
                          "correct_call": "", "wrong_call": "", "no_call": "",
                          "correct_call_pct": round(float(np.mean(acc["correct"])), 4), "wrong_call_pct": round(float(np.mean(acc["wrong"])), 4),
                          "no_call_pct": round(float(np.mean(acc["none"])), 4), "precision_when_called_pct": ""})
write_csv(H.OUT / "three_outcomes.csv", three,
          ["variant", "definition", "system", "system_type", "corpus", "n", "correct_call", "wrong_call", "no_call",
           "correct_call_pct", "wrong_call_pct", "no_call_pct", "precision_when_called_pct"])

# ----------------------------------------------------------------------------- swap rows: what each base system answers
sw = []
for c, K in C.items():
    for label, m in (("swap rows (all)", K.swap), ("swap rows, not leaked", K.swap & ~K.leaked), ("swap rows, leaked", K.swap & K.leaked)):
        n = int(m.sum())
        if n == 0:
            continue
        for s in H.BASE:
            f = K.f[s]
            bench = f["ok"][m]; fixed = f["ok_swapfix"][m]; hit = f["hit"][m]
            both = int((bench & fixed).sum())
            kb = int(bench.sum()); kf = int(fixed.sum()); kn = int((~hit).sum()); ko = int((hit & ~bench & ~fixed).sum())
            sw.append({"corpus": c, "subset": label, "n": n, "system": s,
                       "call_equals_benchmark_gold": kb, "call_equals_swapped_gold": kf, "equals_both": both, "other_call": ko, "no_call": kn,
                       "benchmark_gold_pct": round(100 * kb / n, 2), "swapped_gold_pct": round(100 * kf / n, 2),
                       "other_call_pct": round(100 * ko / n, 2), "no_call_pct": round(100 * kn / n, 2)})
write_csv(H.OUT / "swap_rows_outcomes.csv", sw,
          ["corpus", "subset", "n", "system", "call_equals_benchmark_gold", "call_equals_swapped_gold", "equals_both", "other_call", "no_call",
           "benchmark_gold_pct", "swapped_gold_pct", "other_call_pct", "no_call_pct"])

# ----------------------------------------------------------------------------- console view
def show(variant="all_rows"):
    print(f"\n=== headline ({variant}), percent; columns D0 D1 D2 D3 D4 | D3_strict (supplementary)")
    hdr = f"{'system':34s} " + " | ".join(f"{c:^37s}" for c in ("hermes", "xlam", "macro"))
    print(hdr)
    for system in SYSTEMS:
        cells = []
        for c in H.CORPORA + ["macro"]:
            cells.append(" ".join(f"{val[(variant, system, c, D)][2]:5.1f}" for D in H.DEFS) + f" |{val[(variant, system, c, 'D3_strict')][2]:5.1f}")
        print(f"{system:34s} " + " | ".join(cells))
show("all_rows")
print("\nfirst_of_id effect (max abs change in pp over 32 systems):")
for r in eff:
    print("  ", r)
print("\nthree outcomes, base systems, all rows:")
for r in three:
    if r["variant"] == "all_rows" and r["system_type"] in ("spancall", "llm"):
        print(f"   {r['definition']} {r['corpus']:6s} {r['system']:10s} n={r['n']!s:5s} correct {r['correct_call_pct']:5.1f}  wrong {r['wrong_call_pct']:5.1f}  none {r['no_call_pct']:5.1f}")
print("\nswap rows:")
for r in sw:
    print(f"   {r['corpus']:6s} {r['subset']:22s} n={r['n']:4d} {r['system']:10s} bench {r['benchmark_gold_pct']:5.1f} swapped {r['swapped_gold_pct']:5.1f} other {r['other_call_pct']:5.1f} none {r['no_call_pct']:5.1f} both={r['equals_both']}")
