"""Shared helpers for the Tier 2 re-score (analyst key: tier2).

Subsets follow the FIXED DEFINITIONS of the audit:
  official        = field `correct` under the export's by-id mapping (`off_correct`), no commit required
  committed-only  = field `ok` (hit AND correct) with the prediction stored on the same row
  strict strings  = field `ok_strict`
  leaked row      = Hermes row with ctx_has_gold_call
  clean F row     = stratum F, kind != swap, not leaked
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

AUDIT = Path("/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit")
OUT = AUDIT / "out" / "tier2"
ROWS = OUT / "tier2_rows.jsonl"
TIER1_ROWS = AUDIT / "out" / "tier1_rows.jsonl"

SC = ["ub", "mb"]
FILES = {
    ("hermes", "id"): "full_hermes_eval",
    ("xlam", "id"): "full_xlam_eval",
    ("hermes", "unseen"): "full_hermes_test_ood_schema",
    ("xlam", "unseen"): "full_xlam_test_ood_schema",
    ("hermes", "para"): "full_hermes_test_ood_para",
    ("xlam", "para"): "full_xlam_test_ood_para",
}
SPLITS = list(FILES.values())
ROLE = {v: k[1] for k, v in FILES.items()}
CORPUS = {v: k[0] for k, v in FILES.items()}


def load_rows(path: Path = ROWS) -> List[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ------------------------------------------------------------------ subsets
def is_F(r: dict) -> bool:
    return r["stratum"] == "F"


def leaked(r: dict) -> bool:
    return r["corpus"] == "hermes" and bool(r["ctx_has_gold_call"])


def is_swap(r: dict) -> bool:
    return r["kind"] == "swap"


def clean(r: dict) -> bool:
    return is_F(r) and not is_swap(r) and not leaked(r)


def clean_natural(r: dict) -> bool:
    return clean(r) and r["kind"] == "natural"


def clean_natural_scalar(r: dict) -> bool:
    return clean_natural(r) and r["complexity"] == "normal"


# ------------------------------------------------------------------ rates
def flag(r: dict, sysname: str, key: str) -> bool:
    return bool(r["sys"][sysname].get(key))


def count(rows: Sequence[dict], sysname: str, key: str) -> int:
    return sum(1 for r in rows if flag(r, sysname, key))


def rate(rows: Sequence[dict], sysname: str, key: str) -> Optional[float]:
    n = len(rows)
    return (count(rows, sysname, key) / n) if n else None


def pct(x: Optional[float], nd: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{nd}f}"


# ------------------------------------------------------------------ bootstrap
def cluster_sums(rows: Sequence[dict], sysname: str, key: str, cluster: Callable[[dict], str]):
    """-> list of (n_rows, n_true) per cluster, in a deterministic order."""
    acc: Dict[str, List[int]] = {}
    for r in rows:
        c = acc.setdefault(cluster(r), [0, 0])
        c[0] += 1
        c[1] += int(flag(r, sysname, key))
    return [tuple(acc[k]) for k in sorted(acc)]


def boot_rate(cl: Sequence[tuple], rng: random.Random) -> float:
    """One cluster-bootstrap replicate of a rate (ratio of sums over resampled clusters)."""
    m = len(cl)
    n = t = 0
    for _ in range(m):
        a, b = cl[rng.randrange(m)]
        n += a
        t += b
    return t / n if n else float("nan")


def percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile of an already sorted list (same convention as numpy default)."""
    if not sorted_vals:
        return float("nan")
    idx = (len(sorted_vals) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def two_sample_boot(cl_a: Sequence[tuple], cl_b: Sequence[tuple], *, B: int = 10000, seed: int = 20261215):
    """Unpaired two-sample cluster bootstrap for rate(a) - rate(b); clusters resampled independently
    within each sample. Returns (point, lo95, hi95, share_of_replicates_below_zero)."""
    rng = random.Random(seed)
    pa = sum(t for _, t in cl_a) / sum(n for n, _ in cl_a)
    pb = sum(t for _, t in cl_b) / sum(n for n, _ in cl_b)
    reps = sorted(boot_rate(cl_a, rng) - boot_rate(cl_b, rng) for _ in range(B))
    below = sum(1 for d in reps if d < 0) / B
    return pa - pb, percentile(reps, 0.025), percentile(reps, 0.975), below


# ------------------------------------------------------------------ output
def write_csv(path: Path, rows: List[dict], fields: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False, default=str)
