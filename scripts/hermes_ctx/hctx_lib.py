"""Helpers for the 'hermes_ctx' analysis (Hermes turn structure: gold call present in the context).

Independent of out/tier1_rows.jsonl: the leak check here reads the frozen eval JSONL directly and uses
its own <tool_call> parser (brace matching), not the regex parser of build_rows.py.

All strings from the eval files are treated as data. Nothing from them is executed:
`ast.literal_eval` only parses Python literals (it cannot call functions or run code).
"""
from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

AUDIT = Path("/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit")
REPO = Path("/Users/linhnguyen/Documents/Work/Research/spancall_all/spancall")
EVAL = AUDIT / "eval_v4"
OUT = AUDIT / "out" / "hermes_ctx"
RESULTS = REPO / "results" / "v4_eval"

SYSTEMS = ["ub", "mb", "gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]
SC = ["ub", "mb"]
LLMS = ["gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]


# ----------------------------------------------------------------------------- io
def read_jsonl(path) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1, sort_keys=False, default=str)


def write_csv(path, rows: List[Dict[str, Any]], cols: Optional[List[str]] = None) -> None:
    import csv
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if cols is None:
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ----------------------------------------------------------------------------- stats
def wilson(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """95% Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def pct(k: int, n: int) -> Optional[float]:
    return round(100.0 * k / n, 2) if n else None


def rate_cell(k: int, n: int) -> Dict[str, Any]:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "pct": pct(k, n),
            "ci95_lo": round(100 * lo, 2) if n else None, "ci95_hi": round(100 * hi, 2) if n else None}


# ----------------------------------------------------------------------------- <tool_call> parsing
_OPEN = re.compile(r"<tool_call>", re.IGNORECASE)


def _balanced_object(text: str, start: int) -> Optional[str]:
    """Return the balanced {...} starting at text[start] (handles ' and " quoted strings, escapes)."""
    if start < 0 or start >= len(text) or text[start] != "{":
        return None
    depth = 0
    quote = None
    i = start
    n = len(text)
    while i < n:
        c = text[i]
        if quote is not None:
            if c == "\\":
                i += 2
                continue
            if c == quote:
                quote = None
        else:
            if c in ('"', "'"):
                quote = c
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        i += 1
    return None


def _parse_obj(body: str) -> Optional[Any]:
    try:
        return json.loads(body)
    except Exception:
        pass
    try:
        v = ast.literal_eval(body)  # literals only; no code execution
        return v
    except Exception:
        return None


def tool_calls_in(text: str) -> List[Tuple[Optional[str], Any]]:
    """All <tool_call> payloads in `text` as (name, arguments). arguments is a dict when parseable,
    else None. A block whose JSON cannot be parsed is returned as (None, None)."""
    out: List[Tuple[Optional[str], Any]] = []
    for m in _OPEN.finditer(text or ""):
        close = text.lower().find("</tool_call>", m.end())
        start = text.find("{", m.end())
        if start == -1 or (close != -1 and start > close):
            out.append((None, None))
            continue
        body = _balanced_object(text, start)
        obj = _parse_obj(body) if body else None
        if not isinstance(obj, dict):
            out.append((None, None))
            continue
        name = obj.get("name") or obj.get("function")
        args = obj.get("arguments")
        if isinstance(args, str):
            a2 = _parse_obj(args)
            args = a2 if isinstance(a2, dict) else None
        if args is None and "arguments" not in obj:
            args = {}
        out.append((str(name) if name is not None else None, args if isinstance(args, dict) else None))
    return out


def json_strict_equal(a: Any, b: Any) -> bool:
    """Type-strict structural equality of two JSON values (no coercions; 5 != 5.0 is NOT enforced
    because JSON does not distinguish them, but bool != int and str != number)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(json_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(json_strict_equal(x, y) for x, y in zip(a, b))
    return a == b


# ----------------------------------------------------------------------------- row helpers
def key_kind(key: Any) -> Tuple[str, Optional[int]]:
    """'turn_3' -> ('turn', 3); 'reply_0' -> ('reply', 0); else (other, None)."""
    m = re.fullmatch(r"(turn|reply)_(\d+)", str(key or ""))
    if not m:
        return ("other", None)
    return (m.group(1), int(m.group(2)))


def ctx_rows(raw: Dict[str, Any], which: str) -> List[Tuple[int, str]]:
    """Context rows of one kind ('turn' or 'reply') as (index, value), sorted by index.
    (shuffle rows store the context in permuted order; the key index restores the original order.)"""
    out = []
    for r in raw.get("recent_context") or []:
        if not isinstance(r, dict):
            continue
        k, i = key_kind(r.get("key"))
        if k == which:
            out.append((i, str(r.get("value") or "")))
    out.sort(key=lambda t: t[0])
    return out


def gold_of(raw: Dict[str, Any]) -> Tuple[Optional[str], Dict[str, Any]]:
    calls = raw.get("ground_truth_calls") or []
    if not calls:
        return None, {}
    c = calls[0]
    return c.get("tool_name"), dict(c.get("arguments") or {})


def aug_chain(raw: Dict[str, Any]) -> List[str]:
    md = raw.get("metadata") or {}
    ch = md.get("aug_chain")
    if isinstance(ch, list) and ch:
        return [str(x) for x in ch]
    at = md.get("aug_type")
    return [str(at)] if at else []


def kind_of(raw: Dict[str, Any]) -> str:
    """Same rule as rescore_lib.kind_of (re-implemented so this module stands alone)."""
    sid = str(raw.get("sample_id") or "")
    ch = aug_chain(raw)
    if "adversarial_r7" in ch or "::r7" in sid:
        return "r7"
    if "swap_f" in ch or "::swap_" in sid:
        return "swap"
    if "paraphrase_f" in ch or sid.endswith("::case"):
        return "case"
    if "shuffle_f" in ch:
        return "shuffle"
    return "natural"


# Reserved markers the repository's R7 augmentation injects (spancall/data/augment.py, _ADVERSARIAL_MARKERS).
R7_MARKERS = (
    "<|sep|>", "<|param|>", "<|ctx_enum|>", "<|ctx_meta|>", "<|tool|>",
    "[SEP]", "[PARAM]", "[CTX_ENUM]", "[CTX_META]", "[TOOL]",
    "\uff1c\uff5c\uff53\uff45\uff50\uff5c\uff1e", "\uff3b\uff33\uff25\uff30\uff3d", "\u200b", "\ufffd",
)


def strip_markers(text: str) -> str:
    for m in R7_MARKERS:
        text = text.replace(m, "")
    return text


def leak_info(raw: Dict[str, Any], deep_equal=None) -> Dict[str, Any]:
    """Independent leak check for one eval row.

    leaked_strict : a <tool_call> in a reply_i row has name == gold tool and arguments structurally
                    equal to the gold arguments (type-strict JSON equality).
    leaked_repo   : same, with the repository's `_deep_equal` for the arguments (passed in by caller).
    """
    gt_tool, gt_args = gold_of(raw)
    turns = ctx_rows(raw, "turn")
    replies = ctx_rows(raw, "reply")
    calls: List[Dict[str, Any]] = []
    for idx, val in replies:
        for name, args in tool_calls_in(val):
            calls.append({"reply": idx, "name": name, "args": args})
    n_other_ctx = sum(1 for r in (raw.get("recent_context") or []) if key_kind((r or {}).get("key"))[0] == "other")
    strict = [c for c in calls if c["name"] == gt_tool and c["args"] is not None and json_strict_equal(c["args"], gt_args)]
    if deep_equal is not None:
        repo = [c for c in calls if c["name"] == gt_tool and c["args"] is not None and deep_equal(c["args"], gt_args)]
    else:
        repo = []
    same_tool = [c for c in calls if c["name"] == gt_tool]
    # parse-free textual check: the canonical JSON of the gold call occurs verbatim in a reply row
    canon = json.dumps({"name": gt_tool, "arguments": gt_args}, ensure_ascii=False)
    verbatim = any(canon in val for _, val in replies)
    first_call = calls[0] if calls else None
    # stratum-A marker-injection rows: the injected character can sit inside the <tool_call> JSON.
    # Re-check after deleting the reserved marker strings from the reply rows.
    eq = deep_equal if deep_equal is not None else json_strict_equal
    leaked_stripped = False
    for idx, val in replies:
        for name, args in tool_calls_in(strip_markers(val)):
            if name == gt_tool and args is not None and eq(args, gt_args):
                leaked_stripped = True
    return {
        "leaked_after_marker_strip": bool(leaked_stripped),
        "n_ctx_rows": len(raw.get("recent_context") or []),
        "n_turn_rows": len(turns),
        "n_reply_rows": len(replies),
        "n_other_ctx_rows": n_other_ctx,
        "n_ctx_calls": len(calls),
        "n_unparsed_calls": sum(1 for c in calls if c["name"] is None),
        "has_tool_call_tag": any("<tool_call>" in val.lower() for _, val in replies),
        "same_tool_call": bool(same_tool),
        "leaked_strict": bool(strict),
        "leaked_repo": bool(repo),
        "leaked_verbatim_text": bool(verbatim),
        "gold_reply_idx": (strict[0]["reply"] if strict else (repo[0]["reply"] if repo else None)),
        "gold_is_first_ctx_call": bool(first_call is not None and first_call["name"] == gt_tool
                                       and first_call["args"] is not None
                                       and json_strict_equal(first_call["args"], gt_args)),
        "calls": calls,
    }


# ----------------------------------------------------------------------------- turn structure
def segment(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Reconstruct which user turn each context reply follows.

    The loader stores earlier user turns (turn_0..turn_{H-2}) and all assistant turns except the last
    (reply_0..reply_{R-2}) as two separate lists; the interleaving and the `tool` role turns are not
    stored. In these conversations an assistant turn is either plain text (ends the assistant's move)
    or a <tool_call> turn, which is followed by a tool response (not stored) and then another assistant
    turn. So we walk the replies in index order: each user turn consumes assistant turns up to and
    including the first one WITHOUT a <tool_call>.

    Returns: owners[j] = index of the user turn that reply_j follows (H-1 = the final utterance),
             consistent = every earlier user turn got at least one reply and nothing is left over
             in a way that contradicts the model.
    """
    turns = ctx_rows(raw, "turn")
    replies = ctx_rows(raw, "reply")
    H = len(turns) + 1  # including the final utterance
    owners: List[int] = []
    j = 0
    ok = True
    for h in range(H - 1):           # earlier user turns
        got_text = False
        while j < len(replies):
            is_call = "<tool_call>" in replies[j][1].lower()
            owners.append(h)
            j += 1
            if not is_call:
                got_text = True
                break
        if not got_text:
            ok = False                # ran out of replies before this user turn was closed by text
    # whatever is left follows the final utterance (its closing text reply is the dropped last turn)
    tail = replies[j:]
    for _ in tail:
        owners.append(H - 1)
    tail_all_calls = all("<tool_call>" in v.lower() for _, v in tail)
    if not tail_all_calls:
        ok = False                    # a text reply after the final utterance should have been dropped
    return {"H": H, "owners": owners, "consistent": ok, "n_tail": len(tail)}
