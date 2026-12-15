"""Shared code for the `llm_side` analyses (LLM baselines and scoring sensitivity on clean rows).

Reads ONLY:  out/tier1_rows.jsonl (validated per-row table) and eval_v4/fair_*_eval.jsonl (through
rescore_lib, for the gold-tool schemas the repository's payload comparison needs).
Writes ONLY: out/llm_side/.

Run every script with:
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 <python> -I -B <script.py>

Every string in the eval data is treated as data. Nothing from it is evaluated or executed.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts")
import rescore_lib as L  # noqa: E402

OUTDIR = L.OUT / "llm_side"
SC = ["ub", "mb"]
LLMS = ["gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]
SYS = SC + LLMS
CORPORA = ["hermes", "xlam"]


# ----------------------------------------------------------------------------- loading
def load_rows() -> List[Dict[str, Any]]:
    """Tier 1 rows (3,470) with the repository sample object and the gold-tool schema attached."""
    rows = [json.loads(l) for l in open(L.OUT / "tier1_rows.jsonl", encoding="utf-8")]
    samples = {}
    for split in L.TIER1:
        ss, raws = L.load_split(split)
        for i, (s, raw) in enumerate(zip(ss, raws)):
            samples[(split, i)] = (s, raw)
    for r in rows:
        s, raw = samples[(r["split"], r["row_idx"])]
        assert s.sample_id == r["sample_id"], (s.sample_id, r["sample_id"])
        r["_sample"] = s
        r["_raw"] = raw
        r["_schema"] = L.gt_schema_of(s)
    assert len(rows) == 3470
    return rows


# ----------------------------------------------------------------------------- subsets (fixed definitions)
def is_F(r) -> bool:
    return r["stratum"] == "F"


def is_A(r) -> bool:
    return r["stratum"] == "A"


def is_leaked(r) -> bool:
    return bool(r["ctx_has_gold_call"])


def is_swap(r) -> bool:
    return r["kind"] == "swap"


def is_clean(r) -> bool:
    """clean F rows: stratum F, not a swap row, not a leaked row."""
    return is_F(r) and not is_swap(r) and not is_leaked(r)


SUBSETS: Dict[str, Callable[[Dict[str, Any]], bool]] = {
    "all_F": is_F,
    "leaked_F": lambda r: is_F(r) and is_leaked(r),
    "nonleaked_F": lambda r: is_F(r) and not is_leaked(r),
    "clean_F": is_clean,
    "swap_F": lambda r: is_F(r) and is_swap(r),
    "stratum_A": is_A,
}


def select(rows, corpus: Optional[str], subset: str, first_only: bool = False):
    f = SUBSETS[subset]
    return [r for r in rows
            if (corpus is None or r["corpus"] == corpus) and f(r) and (r["first_of_id"] or not first_only)]


def check_fixed_counts(rows) -> None:
    """The denominators quoted in the task text."""
    exp = {("hermes", "all_F"): 1277, ("xlam", "all_F"): 1277, ("hermes", "stratum_A"): 458, ("xlam", "stratum_A"): 458,
           ("hermes", "leaked_F"): 944, ("xlam", "leaked_F"): 0, ("hermes", "clean_F"): 258, ("xlam", "clean_F"): 1056,
           ("hermes", "nonleaked_F"): 333, ("xlam", "swap_F"): 221, ("hermes", "swap_F"): 148}
    for (c, s), n in exp.items():
        got = len(select(rows, c, s))
        assert got == n, (c, s, got, n)


# ----------------------------------------------------------------------------- output helpers
def pct(k: int, n: int) -> Optional[float]:
    return round(100.0 * k / n, 2) if n else None


def write_csv(name: str, recs: List[Dict[str, Any]], cols: Optional[List[str]] = None) -> Path:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    if cols is None:
        cols = []
        for r in recs:
            for k in r:
                if k not in cols:
                    cols.append(k)
    p = OUTDIR / name
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in recs:
            w.writerow(r)
    print(f"[wrote] {p}  ({len(recs)} rows)")
    return p


def write_json(name: str, obj: Any) -> Path:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    p = OUTDIR / name
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1, default=str)
    print(f"[wrote] {p}")
    return p


# ----------------------------------------------------------------------------- lenient comparison (rule iii)
# number: optional sign, digits (plain or with well-formed thousands separators), optional decimals/exponent,
# allowed to be wrapped in non-alphanumeric characters ("$5.5", "20%", "(30)").  A sign must touch the digits.
_NUM_CORE = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_NUM_RE = re.compile(r"^[^\w+\-.]*(" + _NUM_CORE + r")[^\w]*$")


def to_number(v: Any) -> Optional[float]:
    """Numeric reading of a value: int/float (not bool), or a string that is a number possibly wrapped in
    punctuation/symbols.  None if the value is not numeric."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, str):
        m = _NUM_RE.match(v.strip())
        if not m:
            return None
        try:
            f = float(m.group(1).replace(",", ""))
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def _is_punct(ch: str) -> bool:
    return unicodedata.category(ch)[0] in ("P", "S")


def norm_str(s: str) -> str:
    """case-fold, collapse whitespace runs to one space, strip surrounding punctuation/symbols/whitespace."""
    s = " ".join(s.casefold().split())
    i, j = 0, len(s)
    while i < j and (_is_punct(s[i]) or s[i].isspace()):
        i += 1
    while j > i and (_is_punct(s[j - 1]) or s[j - 1].isspace()):
        j -= 1
    return s[i:j]


def make_lenient(base: Callable[[Any, Any], bool], unordered_lists: bool = False) -> Callable[[Any, Any], bool]:
    """Leaf comparison = `base` (the repository rule or the strict-strings rule) OR
       - both values numeric (see to_number) and numerically equal, OR
       - both strings and equal after norm_str (non-empty).
    Lists are compared element-wise in order (or as multisets when unordered_lists=True), dicts key-wise."""

    def eq(a: Any, b: Any) -> bool:
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                return False
            if not unordered_lists:
                return all(eq(x, y) for x, y in zip(a, b))
            rest = list(b)
            for x in a:
                hit = next((i for i, y in enumerate(rest) if eq(x, y)), None)
                if hit is None:
                    return False
                rest.pop(hit)
            return True
        if isinstance(a, dict) and isinstance(b, dict):
            return set(a.keys()) == set(b.keys()) and all(eq(a[k], b[k]) for k in a)
        if base(a, b):
            return True
        if isinstance(a, bool) or isinstance(b, bool):
            return False                      # booleans: repository behaviour only
        na, nb = to_number(a), to_number(b)
        if na is not None and nb is not None:
            return math.isclose(na, nb, rel_tol=1e-9, abs_tol=1e-12)
        if isinstance(a, str) and isinstance(b, str):
            x, y = norm_str(a), norm_str(b)
            return bool(x) and x == y
        return False

    return eq


EQ_REPO = L._deep_equal                       # rule (i)
EQ_STRICT = L._deep_equal_strict              # rule (ii)
EQ_LENIENT = make_lenient(L._deep_equal)      # rule (iii): repository rule + normalisation
EQ_LENIENT_NOPREFIX = make_lenient(L._deep_equal_strict)             # supplementary: strict-strings rule + normalisation
EQ_LENIENT_UNORDERED = make_lenient(L._deep_equal, unordered_lists=True)  # supplementary: (iii) + arrays as multisets


def committed_match(r, name: str, eq, *, renest: bool = False, gold: Optional[dict] = None) -> bool:
    """hit AND tool == gold tool AND payload equal to gold under leaf comparison `eq`.
    renest=True re-nests dotted keys of the payload with the predicted tool's object_paths first."""
    x = r["sys"][name]
    if not x["hit"] or x["tool"] != r["gold_tool"]:
        return False
    payload = x["payload"]
    if renest:
        payload = L.unflatten_payload(r["_sample"], x["tool"], payload)
    g = r["gold_args"] if gold is None else gold
    return bool(L.payload_equal_with(g, payload, r["_schema"], eq))


# ----------------------------------------------------------------------------- key/value diff consistent with the scorer
def norm_pair(expected: Any, actual: Any, schema) -> Optional[Tuple[dict, dict]]:
    """The optional-default / None normalisation that the repository's payload_equal applies before it compares
    key sets.  Returns (exp, act) or None when either side is not a dict."""
    if not isinstance(expected, dict) or not isinstance(actual, dict):
        return None
    exp, act = dict(expected), dict(actual)
    if schema is not None:
        for p in getattr(schema, "parameters", []):
            name = getattr(p, "name", None)
            if name is None:
                continue
            if not getattr(p, "required", True):
                d = getattr(p, "default", None)
                if name not in act and d is not None:
                    act[name] = d
                if name not in exp and d is not None:
                    exp[name] = d
                if name not in act and exp.get(name) is None:
                    act[name] = None
                if name not in exp and act.get(name) is None:
                    exp[name] = None
                if name in act and act[name] == d and name not in exp:
                    exp[name] = d
                if name in exp and exp[name] == d and name not in act:
                    act[name] = d
    for k in list(act.keys()):
        if act[k] is None and k not in exp:
            del act[k]
    for k in list(exp.keys()):
        if exp[k] is None and k not in act:
            del exp[k]
    return exp, act


CATS = ["no_call", "wrong_tool", "diff_keys", "wrong_value", "exact"]


def taxonomy(r, name: str, eq=EQ_REPO, *, renest: bool = False) -> Tuple[str, Dict[str, Any]]:
    """Mutually exclusive category of one (row, system) under leaf comparison `eq`:
       no_call     : the system did not commit to a call (hit False)
       wrong_tool  : committed, predicted tool != gold tool
       diff_keys   : committed, right tool, key sets differ after the scorer's optional/None normalisation
       wrong_value : committed, right tool, same key set, at least one value differs
       exact       : committed, right tool, payload equal
    Returns (category, detail)."""
    x = r["sys"][name]
    if not x["hit"]:
        return "no_call", {}
    if x["tool"] != r["gold_tool"]:
        return "wrong_tool", {}
    payload = x["payload"]
    if renest:
        payload = L.unflatten_payload(r["_sample"], x["tool"], payload)
    if L.payload_equal_with(r["gold_args"], payload, r["_schema"], eq):
        return "exact", {}
    np_ = norm_pair(r["gold_args"], payload, r["_schema"])
    if np_ is None:
        return "diff_keys", {"missing": sorted(r["gold_args"].keys()), "extra": [], "non_dict_payload": True}
    exp, act = np_
    if set(exp) != set(act):
        return "diff_keys", {"missing": sorted(set(exp) - set(act)), "extra": sorted(set(act) - set(exp)),
                             "dotted_extra": sorted(k for k in set(act) - set(exp) if "." in str(k))}
    wrong = [(k, exp[k], act[k]) for k in exp if not eq(exp[k], act[k])]
    assert wrong, "payload differs but no differing key found"
    return "wrong_value", {"wrong": wrong}


# ----------------------------------------------------------------------------- uncertainty
def wilson(k: int, n: int, z: float = 1.959963984540054) -> Tuple[Optional[float], Optional[float]]:
    if n == 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(100 * (mid - half), 2), round(100 * (mid + half), 2)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts (b = only first right, c = only second right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)
