"""Sanity checks: counts quoted in the task, cluster structure, flag consistency, first-pass numbers."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hl_common as H

C, rows = H.load_corpora()
out = {}
for c, K in C.items():
    info = {}
    info["n_F"] = int(K.n)
    info["kinds"] = dict(Counter(K.kind.tolist()))
    info["n_swap"] = int(K.swap.sum())
    info["n_leaked"] = int(K.leaked.sum())
    info["n_leaked_and_swap"] = int((K.leaked & K.swap).sum())
    info["n_nonleaked"] = int((~K.leaked).sum())
    info["n_clean"] = int(K.clean.sum())
    n_recent = np.array([r["n_recent"] for r in K.rows])
    info["n_with_context"] = int((n_recent > 0).sum())
    info["n_with_context_and_leaked"] = int(((n_recent > 0) & K.leaked).sum())
    info["n_dup_rows"] = int(K.dup.sum())
    info["n_not_first_of_id"] = int((~K.first).sum())
    info["n_unique_ids"] = int(len(set(K.sid.tolist())))
    # duplicated ids across the whole split (F + A)
    allr = [r for r in rows if r["corpus"] == c]
    cnt = Counter(r["sample_id"] for r in allr)
    info["split_dup_ids"] = int(sum(1 for v in cnt.values() if v > 1))
    info["split_dup_ids_in_F"] = int(sum(1 for k, v in Counter(K.sid.tolist()).items() if v > 1))
    info["dup_kinds"] = dict(Counter(K.kind[K.dup].tolist()))
    info["dup_not_first_kinds"] = dict(Counter(K.kind[~K.first].tolist()))
    info["dup_rows_clean"] = int((K.dup & K.clean).sum())
    info["not_first_rows_clean"] = int(((~K.first) & K.clean).sum())
    # clusters
    info["n_roots_F"] = int(K.n_clusters)
    sizes = np.bincount(K.cl)
    info["cluster_size_hist_F"] = {int(k): int(v) for k, v in sorted(Counter(sizes.tolist()).items())}
    clc = K.cl[K.clean]
    szc = np.bincount(clc, minlength=K.n_clusters)
    szc = szc[szc > 0]
    info["n_roots_clean"] = int(len(szc))
    info["cluster_size_hist_clean"] = {int(k): int(v) for k, v in sorted(Counter(szc.tolist()).items())}
    # do roots mix leaked / non-leaked, swap / non-swap?
    mix = 0
    for g in range(K.n_clusters):
        m = K.cl == g
        if K.clean[m].any() and (~K.clean[m]).any():
            mix += 1
    info["n_roots_with_both_clean_and_nonclean_rows"] = mix
    # root ids shared with stratum A
    rootsA = set(r["root"] for r in allr if r["stratum"] == "A")
    info["n_roots_F_also_in_A"] = int(len(set(K.root.tolist()) & rootsA))
    # flags
    fl = {}
    for s in H.BASE:
        f = K.f[s]
        d = {
            "hit": int(f["hit"].sum()), "correct": int(f["correct"].sum()), "ok": int(f["ok"].sum()),
            "ok_strict": int(f["ok_strict"].sum()),
            "correct_without_hit": int((f["correct"] & ~f["hit"]).sum()),
            "ok_equals_hit_and_correct": bool(np.array_equal(f["ok"], f["hit"] & f["correct"])),
            "ok_strict_subset_of_ok": bool((f["ok_strict"] <= f["ok"]).all()),
        }
        if s in H.SC:
            d["off_correct"] = int(f["off_correct"].sum()); d["off_hit"] = int(f["off_hit"].sum())
            d["rows_where_off_correct_differs"] = int((f["off_correct"] != f["correct"]).sum())
            d["rows_where_off_hit_differs"] = int((f["off_hit"] != f["hit"]).sum())
            d["rows_where_off_rs_gate_differs"] = int((f["off_rs_gate"] != f["rs_gate"]).sum())
            d["rs_gate"] = int(f["rs_gate"].sum())
        else:
            d["tok_missing"] = int(f["tok_missing"].sum()); d["llm_error"] = int(f["llm_error"].sum())
            d["tok_zero_rows"] = int(((f["tok_in"] + f["tok_out"]) == 0).sum())
            d["mean_tok_in"] = float(f["tok_in"].mean()); d["mean_tok_out"] = float(f["tok_out"].mean())
        fl[s] = d
    info["flags"] = fl
    out[c] = info

# all-rows (F + A) token means, to check against the export (n_total = 1735)
chk = {}
for c in H.CORPORA:
    allr = [r for r in rows if r["corpus"] == c]
    for s in H.LLMS:
        ti = np.array([float(r["sys"][s]["tok_in"] or 0) for r in allr]); to = np.array([float(r["sys"][s]["tok_out"] or 0) for r in allr])
        chk[f"{c}|{s}"] = {"n": len(allr), "tok_in_mean": float(ti.mean()), "tok_out_mean": float(to.mean())}
out["token_means_all_1735_rows"] = chk
json.dump(out, open(H.OUT / "sanity_counts.json", "w"), indent=1)
for c in H.CORPORA:
    i = out[c]
    print(f"== {c}")
    for k, v in i.items():
        if k != "flags":
            print("  ", k, v)
    for s, d in i["flags"].items():
        print("     ", s, d)
print(json.dumps(chk, indent=0)[:1500])
