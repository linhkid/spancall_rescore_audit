"""Paired bootstrap for accuracy differences on Tier 1 stratum F.

Primary scheme : cluster bootstrap, cluster = root (source example), 10,000 resamples, fixed seed.
Comparison     : plain row-level bootstrap (what the repository's export script does).
Sensitivity    : coarser clusters (rows sharing a root OR an identical (utterance, gold call); rows sharing a gold tool name).

Differences    : SpanCall - LLM (12), Router - LLM (12), Router+Schema - LLM (12), UB - MB (1), per corpus and macro.
                 Macro = mean of the two corpus statistics, each corpus resampled separately (independent streams).
Statistic      : ratio of sums, i.e. mean over the resampled rows of (flag_A - flag_B).
Definitions    : D0..D4 (D1 and D3 are the ones requested; the others come for free).
Also           : level (single-system) intervals for all 32 systems.

Outputs: out/headline/bootstrap_diffs.csv, bootstrap_levels.csv, bootstrap_meta.json
Usage  : <python> -I -B 20_bootstrap.py
"""
import csv, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hl_common as H

B = H.N_BOOT
C, rows = H.load_corpora()
SYSTEMS = H.all_systems()

# ----------------------------------------------------------------------------- comparisons
COMPS = []   # (family, A, B)
for sc in H.SC:
    for llm in H.LLMS:
        COMPS.append(("spancall_minus_llm", sc, llm))
for sc in H.SC:
    for llm in H.LLMS:
        COMPS.append(("router_minus_llm", f"router:{sc}+{llm}", llm))
for sc in H.SC:
    for llm in H.LLMS:
        COMPS.append(("router_schema_minus_llm", f"router_schema:{sc}+{llm}", llm))
COMPS.append(("ub_minus_mb", "ub", "mb"))
J = len(COMPS)


# ----------------------------------------------------------------------------- cluster schemes
def relabel(labels):
    idx = {}
    return np.array([idx.setdefault(x, len(idx)) for x in labels], dtype=np.int64), len(idx)


def union_find_components(keys_per_row):
    """Connected components where rows sharing ANY key are linked. keys_per_row: list of tuples of hashable keys."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for ks in keys_per_row:
        r0 = find(ks[0])
        for k in ks[1:]:
            r = find(k)
            if r != r0:
                parent[r] = r0
    return [find(ks[0]) for ks in keys_per_row]


def cluster_labels(K, scheme):
    if scheme == "row":
        return list(range(K.n))
    if scheme == "root":
        return K.root.tolist()
    if scheme == "root_or_same_text_and_gold":
        keys = []
        for i, r in enumerate(K.rows):
            content = ("C", r["utterance"].strip().casefold(), r["gold_tool"], json.dumps(r["gold_args"], sort_keys=True, ensure_ascii=False))
            keys.append((("R", K.root[i]), content))
        return union_find_components(keys)
    if scheme == "gold_tool":
        # a root has one gold tool, so these clusters are unions of root clusters
        keys = [(("T", str(r["gold_tool"])), ("R", K.root[i])) for i, r in enumerate(K.rows)]
        return union_find_components(keys)
    raise ValueError(scheme)


SCHEMES = ["root", "row", "root_or_same_text_and_gold", "gold_tool"]
SCHEME_ID = {s: i for i, s in enumerate(SCHEMES)}
VARIANTS = ["all_rows", "first_of_id"]
DEFS = H.DEFS


def resample_stats(d_rows, cl, G, rng):
    """d_rows: (n, J) per-row values; cl: cluster index per row in 0..G-1. Returns (B, J) ratio-of-sums statistics."""
    Jn = d_rows.shape[1]
    Dg = np.zeros((G, Jn), dtype=np.float64)
    np.add.at(Dg, cl, d_rows)
    mg = np.bincount(cl, minlength=G).astype(np.float64)
    out = np.empty((B, Jn), dtype=np.float64)
    chunk = 500
    p = np.full(G, 1.0 / G)
    for s in range(0, B, chunk):
        k = min(chunk, B - s)
        W = rng.multinomial(G, p, size=k).astype(np.float64)   # (k, G): how often each cluster is drawn
        out[s:s + k] = (W @ Dg) / (W @ mg)[:, None]
    return out, Dg, mg


def summarize(obs, st):
    lo, hi = np.percentile(st, [2.5, 97.5])
    n_le = int((st <= 0).sum()); n_ge = int((st >= 0).sum())
    p_pct = min(1.0, 2.0 * min((1 + n_le) / (B + 1), (1 + n_ge) / (B + 1)))
    p_shift = (1 + int((np.abs(st - obs) >= abs(obs) - 1e-15).sum())) / (B + 1)
    return {"ci_lo": float(lo), "ci_hi": float(hi), "se_boot": float(st.std(ddof=1)), "p_two_sided": float(p_pct), "p_shift": float(p_shift),
            "boot_mean": float(st.mean())}


def analytic_se(Dg, mg, obs):
    """Cluster-robust (linearised) SE of a ratio of sums; equals sd/sqrt(n) when every cluster is one row."""
    G = len(mg); n = mg.sum()
    resid = Dg - mg * obs
    return float(np.sqrt(G / (G - 1.0) * (resid ** 2).sum()) / n)


t0 = time.time()
diff_rows = []
level_rows = []
meta = {"n_boot": B, "seed": H.SEED, "schemes": SCHEMES, "clusters": {}}
store = {}   # (variant, D, scheme, corpus) -> (obs (J,), stats (B, J))
for vi, variant in enumerate(VARIANTS):
    for di, D in enumerate(DEFS):
        for scheme in SCHEMES:
            if variant == "first_of_id" and scheme not in ("root", "row"):
                continue
            if D not in ("D1", "D3") and scheme not in ("root", "row"):
                continue
            per_corpus = {}
            for ci, (c, K) in enumerate(C.items()):
                m = K.mask(D)
                if variant == "first_of_id":
                    m = m & K.first
                labels = cluster_labels(K, scheme)
                lab_sub = [labels[i] for i in np.flatnonzero(m)]
                cl, G = relabel(lab_sub)
                n = int(m.sum())
                # per-row differences for the J comparisons and levels for the 32 systems
                flags = {s: K.sys_flag(s, D)[m].astype(np.float64) for s in SYSTEMS}
                d = np.stack([flags[a] - flags[b] for _, a, b in COMPS], axis=1)
                lv = np.stack([flags[s] for s in SYSTEMS], axis=1)
                rng = np.random.default_rng([H.SEED, vi, di, SCHEME_ID[scheme], ci])
                st, Dg, mg = resample_stats(np.concatenate([d, lv], axis=1), cl, G, rng)
                obs = np.concatenate([d, lv], axis=1).mean(axis=0)
                per_corpus[c] = (obs, st, n, G, Dg, mg)
                meta["clusters"][f"{variant}|{D}|{scheme}|{c}"] = {"n_rows": n, "n_clusters": int(G), "max_cluster_size": int(mg.max()),
                                                                   "n_clusters_size_gt1": int((mg > 1).sum())}
            # macro: average of the two corpus statistics, independent resamples
            obs_m = 0.5 * (per_corpus["hermes"][0] + per_corpus["xlam"][0])
            st_m = 0.5 * (per_corpus["hermes"][1] + per_corpus["xlam"][1])
            for c in H.CORPORA + ["macro"]:
                if c == "macro":
                    obs, st = obs_m, st_m
                    n = f"{per_corpus['hermes'][2]}+{per_corpus['xlam'][2]}"; G = f"{per_corpus['hermes'][3]}+{per_corpus['xlam'][3]}"
                else:
                    obs, st, n, G, Dg, mg = per_corpus[c]
                for j, (fam, a, b) in enumerate(COMPS):
                    s = summarize(obs[j], st[:, j])
                    if c == "macro":
                        se_an = 0.5 * np.sqrt(analytic_se(per_corpus["hermes"][4][:, j], per_corpus["hermes"][5], per_corpus["hermes"][0][j]) ** 2 +
                                              analytic_se(per_corpus["xlam"][4][:, j], per_corpus["xlam"][5], per_corpus["xlam"][0][j]) ** 2)
                    else:
                        se_an = analytic_se(Dg[:, j], mg, obs[j])
                    diff_rows.append({"variant": variant, "definition": D, "scheme": scheme, "corpus": c, "family": fam, "A": a, "B": b,
                                      "n_rows": n, "n_clusters": G, "diff_pp": 100 * obs[j], "ci_lo_pp": 100 * s["ci_lo"], "ci_hi_pp": 100 * s["ci_hi"],
                                      "se_boot_pp": 100 * s["se_boot"], "se_analytic_pp": 100 * se_an,
                                      "p_two_sided": s["p_two_sided"], "p_shift": s["p_shift"], "boot_mean_pp": 100 * s["boot_mean"]})
                for k, sysname in enumerate(SYSTEMS):
                    jj = J + k
                    lo, hi = np.percentile(st[:, jj], [2.5, 97.5])
                    level_rows.append({"variant": variant, "definition": D, "scheme": scheme, "corpus": c, "system": sysname, "n_rows": n, "n_clusters": G,
                                       "pct": 100 * obs[jj], "ci_lo": 100 * lo, "ci_hi": 100 * hi, "se_boot": 100 * st[:, jj].std(ddof=1)})
            print(f"[{time.time() - t0:6.1f}s] {variant} {D} {scheme} done", flush=True)

fields = ["variant", "definition", "scheme", "corpus", "family", "A", "B", "n_rows", "n_clusters", "diff_pp", "ci_lo_pp", "ci_hi_pp",
          "se_boot_pp", "se_analytic_pp", "p_two_sided", "p_shift", "boot_mean_pp"]
with open(H.OUT / "bootstrap_diffs.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
    for r in diff_rows:
        w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
fields = ["variant", "definition", "scheme", "corpus", "system", "n_rows", "n_clusters", "pct", "ci_lo", "ci_hi", "se_boot"]
with open(H.OUT / "bootstrap_levels.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
    for r in level_rows:
        w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
meta["p_value_definition"] = ("p_two_sided = min(1, 2*min((1+#{d*<=0})/(B+1), (1+#{d*>=0})/(B+1))) (percentile inversion; smallest attainable value 2/(B+1)); "
                              "p_shift = (1+#{|d*-d|>=|d|})/(B+1) (null-shifted, Berg-Kirkpatrick style)")
meta["min_attainable_p_two_sided"] = 2.0 / (B + 1)
meta["n_comparisons_per_cell"] = J
json.dump(meta, open(H.OUT / "bootstrap_meta.json", "w"), indent=1)
print("wrote bootstrap_diffs.csv", len(diff_rows), "rows; bootstrap_levels.csv", len(level_rows), "rows")
