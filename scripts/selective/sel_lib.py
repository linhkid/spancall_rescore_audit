"""Helpers for the selective-prediction / routing re-score (key: selective).

Reads only out/selective/rows_compact.jsonl (built by 01_prep_rows.py from the validated tier1_rows.jsonl).
No repository imports, no model runs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

AUDIT = Path("/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit")
OUT = AUDIT / "out" / "selective"
SC = ["ub", "mb"]
LLMS = ["gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]
CORPORA = ["hermes", "xlam"]
INF = float("inf")

# (row set, metric) pairs analysed.  metric decides which correctness flags are used:
#   committed : SpanCall right = ok (hit AND correct), commit flag = hit           ; LLM right = ok
#   strict    : SpanCall right = ok_strict                                          ; LLM right = ok_strict
#   official  : paper composition: commit flag = off_hit, right = off_correct, gate = off_rs_gate,
#               conf = off_conf (by-id mapping, last row wins)                      ; LLM right = correct
#   swapfix   : as committed, but swap rows are scored against the swapped gold (ok_swapfix)
METRICS = {
    "committed": dict(sc_hit="hit", sc_right="ok", sc_gate="rs_gate", sc_conf="conf", sc_margin="margin", llm_right="ok"),
    "strict": dict(sc_hit="hit", sc_right="ok_strict", sc_gate="rs_gate", sc_conf="conf", sc_margin="margin", llm_right="ok_strict"),
    "official": dict(sc_hit="off_hit", sc_right="off_correct", sc_gate="off_rs_gate", sc_conf="off_conf", sc_margin="off_margin", llm_right="correct"),
    "swapfix": dict(sc_hit="hit", sc_right="ok_swapfix", sc_gate="rs_gate", sc_conf="conf", sc_margin="margin", llm_right="ok_swapfix"),
}


def load_rows() -> List[dict]:
    return [json.loads(l) for l in open(OUT / "rows_compact.jsonl", encoding="utf-8")]


def subset(rows: Sequence[dict], corpus: str, rowset: str, first_only: bool = False) -> List[dict]:
    return [r for r in rows if r["corpus"] == corpus and r[rowset] and (r["first_of_id"] or not first_only)]


class View:
    """Arrays for one (row list, metric): per-backbone SpanCall arrays and per-LLM arrays."""

    def __init__(self, rows: Sequence[dict], metric: str):
        f = METRICS[metric]
        self.metric = metric
        self.n = len(rows)
        self.rows = list(rows)
        roots = [r["root"] for r in rows]
        uniq = {u: i for i, u in enumerate(dict.fromkeys(roots))}
        self.cluster = np.array([uniq[u] for u in roots], dtype=np.int64)
        self.n_clusters = len(uniq)
        self.sc: Dict[str, Dict[str, np.ndarray]] = {}
        for k in SC:
            self.sc[k] = {
                "commit": np.array([bool(r[k][f["sc_hit"]]) for r in rows], dtype=bool),
                "right_raw": np.array([bool(r[k][f["sc_right"]]) for r in rows], dtype=bool),
                "gate": np.array([bool(r[k][f["sc_gate"]]) for r in rows], dtype=bool),
                "conf": np.array([float(r[k][f["sc_conf"]]) for r in rows], dtype=float),
                "margin": np.array([float(r[k][f["sc_margin"]]) for r in rows], dtype=float),
            }
            # "right if SpanCall's call is used": requires the commit flag (for metric=official, off_correct can be
            # true without a commit, but a router only uses SpanCall when it committed)
            self.sc[k]["right"] = self.sc[k]["right_raw"] & self.sc[k]["commit"]
        self.llm: Dict[str, Dict[str, np.ndarray]] = {}
        for m in LLMS:
            self.llm[m] = {
                "right": np.array([bool(r[m][f["llm_right"]]) for r in rows], dtype=bool),
                "tok": np.array([r[m]["tok_in"] + r[m]["tok_out"] for r in rows], dtype=float),
            }
        self.agree_strict = np.array([bool(r["agree_strict"]) for r in rows], dtype=bool)
        self.agree_loose = np.array([bool(r["agree_loose"]) for r in rows], dtype=bool)


# ----------------------------------------------------------------------------- statistics
def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties. NaN if one class is empty."""
    label = np.asarray(label, dtype=bool)
    score = np.asarray(score, dtype=float)
    n1 = int(label.sum()); n0 = int((~label).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s), dtype=float)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    r = np.empty(len(s), dtype=float)
    r[order] = ranks
    return float((r[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def auroc_boot(score: np.ndarray, label: np.ndarray, W: np.ndarray):
    """Cluster-bootstrap replicates of the AUROC given row weights W (B x n). Returns array (B,)."""
    label = np.asarray(label, dtype=bool)
    sp, sn = score[label], score[~label]
    if len(sp) == 0 or len(sn) == 0:
        return np.full(W.shape[0], np.nan)
    C = (sp[:, None] > sn[None, :]).astype(np.float32) + 0.5 * (sp[:, None] == sn[None, :]).astype(np.float32)
    Wp = W[:, label].astype(np.float32); Wn = W[:, ~label].astype(np.float32)
    num = np.einsum("bi,bi->b", Wp @ C, Wn)
    den = Wp.sum(1) * Wn.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def boot_weights(cluster: np.ndarray, n_clusters: int, B: int, seed: int) -> np.ndarray:
    """Cluster bootstrap: resample clusters (roots) with replacement; returns per-row weights (B x n), float32."""
    rng = np.random.default_rng(seed)
    out = np.empty((B, len(cluster)), dtype=np.float32)
    step = 1000
    p = np.full(n_clusters, 1.0 / n_clusters)
    for a in range(0, B, step):
        b = min(B, a + step)
        counts = rng.multinomial(n_clusters, p, size=b - a)
        out[a:b] = counts[:, cluster]
    return out


def pct(x: np.ndarray, lo=2.5, hi=97.5):
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(x, lo)), float(np.percentile(x, hi)))


def wilson(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (float((c - h) / d), float((c + h) / d))


# ----------------------------------------------------------------------------- routers
def eligible(view: View, k: str, router: str) -> np.ndarray:
    """Rows where SpanCall's call may be used before any confidence threshold."""
    e = view.sc[k]["commit"].copy()
    if router == "router_schema":
        e &= ~view.sc[k]["gate"]
    elif router != "router":
        raise ValueError(router)
    return e


def use_sc_mask(view: View, k: str, router: str, tau: float) -> np.ndarray:
    return eligible(view, k, router) & (view.sc[k]["conf"] >= tau)


def router_stats(use_sc: np.ndarray, sc_right: np.ndarray, llm_right: np.ndarray, tok: np.ndarray) -> dict:
    n = len(use_sc)
    acc_vec = np.where(use_sc, sc_right, llm_right)
    taken = int(use_sc.sum())
    return {
        "n": n,
        "acc_router": float(acc_vec.mean()) if n else float("nan"),
        "acc_llm": float(llm_right.mean()) if n else float("nan"),
        "diff": float(acc_vec.mean() - llm_right.mean()) if n else float("nan"),
        "n_taken": taken,
        "coverage": taken / n if n else float("nan"),
        "llm_share": 1.0 - taken / n if n else float("nan"),
        "precision_taken": float(sc_right[use_sc].mean()) if taken else float("nan"),
        "llm_acc_on_taken": float(llm_right[use_sc].mean()) if taken else float("nan"),
        "token_saving": float(tok[use_sc].sum() / tok.sum()) if tok.sum() > 0 else float("nan"),
        "tok_per_row_router": float(tok[~use_sc].sum() / n) if n else float("nan"),
        "tok_per_row_llm": float(tok.sum() / n) if n else float("nan"),
    }


def threshold_candidates(conf_elig_sorted_desc: np.ndarray) -> np.ndarray:
    """Boolean mask over positions j (0-based, sorted by conf desc): True if cutting after j is a valid threshold
    (i.e. conf[j] != conf[j+1] or j is last), so tied rows always enter together."""
    c = conf_elig_sorted_desc
    if len(c) == 0:
        return np.zeros(0, dtype=bool)
    v = np.ones(len(c), dtype=bool)
    v[:-1] = c[:-1] != c[1:]
    return v


def choose_tau(conf: np.ndarray, d: np.ndarray, elig: np.ndarray, rule: str, w: Optional[np.ndarray] = None):
    """Choose a confidence threshold on a tuning set.

    conf, d (= sc_right - llm_right, per row), elig: arrays over the tuning rows.
    rule 'max_acc': threshold maximising router accuracy (ties -> lowest threshold = most rows on the fast track)
    rule 'parity' : lowest threshold whose router accuracy is >= LLM-only accuracy on the tuning rows
    Candidates: every distinct confidence value among eligible rows (commit iff conf >= tau), and +inf (LLM only).
    w: optional (B x n) weights -> returns an array of B thresholds; else a float.
    """
    idx = np.where(elig)[0]
    order = idx[np.argsort(-conf[idx], kind="mergesort")]
    c = conf[order]
    valid = threshold_candidates(c)
    dd = d[order].astype(np.float64)
    if w is None:
        cum = np.cumsum(dd)[None, :]
    else:
        cum = np.cumsum(w[:, order].astype(np.float64) * dd[None, :], axis=1)
    B = cum.shape[0]
    if len(c) == 0:
        taus = np.full(B, INF)
        return taus if w is not None else float(taus[0])
    # gains G_k for k=0..K ; k=0 -> 0 (LLM only)
    G = np.concatenate([np.zeros((B, 1)), cum], axis=1)
    ok = np.concatenate([[True], valid])
    if rule == "max_acc":
        Gm = np.where(ok[None, :], G, -np.inf)
        # ties -> largest k : argmax on reversed
        k = G.shape[1] - 1 - np.argmax(Gm[:, ::-1], axis=1)
    elif rule == "parity":
        good = ok[None, :] & (G >= -1e-9)
        k = G.shape[1] - 1 - np.argmax(good[:, ::-1], axis=1)
    else:
        raise ValueError(rule)
    taus = np.where(k == 0, INF, c[np.maximum(k, 1) - 1])
    return taus if w is not None else float(taus[0])


def apply_tau_boot(conf: np.ndarray, d: np.ndarray, elig: np.ndarray, taus: np.ndarray, w: np.ndarray) -> np.ndarray:
    """diff replicates on a test set when replicate b uses threshold taus[b] and row weights w[b]."""
    idx = np.where(elig)[0]
    order = idx[np.argsort(-conf[idx], kind="mergesort")]
    c = conf[order]
    cum = np.cumsum(w[:, order].astype(np.float64) * d[order].astype(np.float64)[None, :], axis=1)
    G = np.concatenate([np.zeros((w.shape[0], 1)), cum], axis=1)
    # k_b = number of eligible rows with conf >= tau_b ; c is descending
    k = np.searchsorted(-c, -taus, side="right")
    return G[np.arange(w.shape[0]), k] / w.sum(1).astype(np.float64)
