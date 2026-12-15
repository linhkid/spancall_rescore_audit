"""Shared helpers for the SpanCall re-scoring audit.

Everything here reuses the repository's own loaders and scorer so that the
"official" numbers are reproduced exactly; corrected definitions are layered on top.

Run every script with:  <python> -I -B script.py   (isolated, no bytecode)
The repository is read-only; write only under rescore_audit/.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = Path("/Users/linhnguyen/Documents/Work/Research/spancall_all/spancall")
AUDIT = Path("/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit")
EVAL = AUDIT / "eval_v4"          # rebuilt frozen eval files (gold labels)
RESULTS = REPO / "results" / "v4_eval"  # stored predictions (read-only)
OUT = AUDIT / "out"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from spancall.eval.llm_parity import load_jsonl, load_samples, lean_pred_row  # noqa: E402
from spancall.eval.hybrid_fill import find_tool_schema, is_complex_tool  # noqa: E402
import spancall.eval.toolcall.evaluator as _evaluator  # noqa: E402
from spancall.eval.toolcall.evaluator import ToolCallEvaluator, payload_equal, _deep_equal, _norm_number  # noqa: E402
from spancall.lean.eval_p1 import classify_eval_cohort, classify_sample_complexity  # noqa: E402
from spancall.data.flatten import unflatten_args  # noqa: E402

SC_MODELS = {"mb": "spancall_v4_modernbert_8k", "ub": "spancall_v4_ultrabert_32k"}
LLM_SLUGS = [
    "google-gemma-4-26b-a4b-it-noreasoning",
    "google-gemma-4-26b-a4b-it-reasoning",
    "openai-gpt-oss-120b-low-reasoning",
    "openai-gpt-oss-120b-reasoning",
    "qwen4-35b-a3b-noreasoning",
    "qwen4-35b-a3b-reasoning",
]
LLM_SHORT = {
    "google-gemma-4-26b-a4b-it-noreasoning": "gemma_nr",
    "google-gemma-4-26b-a4b-it-reasoning": "gemma_r",
    "openai-gpt-oss-120b-low-reasoning": "gptoss_low",
    "openai-gpt-oss-120b-reasoning": "gptoss_r",
    "qwen4-35b-a3b-noreasoning": "qwen_nr",
    "qwen4-35b-a3b-reasoning": "qwen_r",
}
TIER1 = ["fair_hermes_eval", "fair_xlam_eval"]
TIER2 = [
    "full_hermes_eval", "full_xlam_eval",
    "full_hermes_test_ood_schema", "full_xlam_test_ood_schema",
    "full_hermes_test_ood_para", "full_xlam_test_ood_para",
    "full_hermes_test_adversarial", "full_xlam_test_adversarial",
]

_EV = ToolCallEvaluator()


# ----------------------------------------------------------------------------- loading
def load_split(split: str):
    """-> (samples: List[UnifiedSample], raw_rows: List[dict]) in file order."""
    return load_samples(EVAL / f"{split}.jsonl")


def sc_pred_rows(model_key: str, split: str) -> List[Dict[str, Any]]:
    """SpanCall prediction rows in FILE ORDER (one per eval row, incl. duplicate ids)."""
    return [lean_pred_row(r) for r in load_jsonl(RESULTS / SC_MODELS[model_key] / f"preds_{split}_twostep.jsonl")]


def sc_preds_by_id(model_key: str, split: str) -> Dict[str, Dict[str, Any]]:
    """Official mapping used by the export: by sample_id, LAST row wins."""
    return {str(r["sample_id"]): r for r in sc_pred_rows(model_key, split)}


def llm_preds_by_id(slug: str, split: str) -> Dict[str, Dict[str, Any]]:
    return {str(r["sample_id"]): r for r in load_jsonl(RESULTS / "llm" / slug / f"{split}_preds.jsonl")}


def empty_pred(sid: str) -> Dict[str, Any]:
    return {"sample_id": sid, "hit": False, "payload": None}


# ----------------------------------------------------------------------------- row attributes
def root_id(sample_id: str) -> str:
    """Source-example id: the first two '::' components (e.g. 'glaive_func_calling::<uuid>', 'xlam::123')."""
    parts = str(sample_id).split("::")
    return "::".join(parts[:2])


def aug_chain(raw: Dict[str, Any]) -> List[str]:
    md = raw.get("metadata") or {}
    ch = md.get("aug_chain")
    if isinstance(ch, list) and ch:
        return [str(x) for x in ch]
    at = md.get("aug_type")
    return [str(at)] if at else []


def kind_of(raw: Dict[str, Any]) -> str:
    """natural | shuffle | case | swap | r7.  'swap' wins whenever a swap is anywhere in the chain
    (a case-toggle of a swap row still carries the swapped utterance)."""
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


def gold_call(raw: Dict[str, Any]) -> Tuple[Optional[str], Dict[str, Any]]:
    calls = raw.get("ground_truth_calls") or []
    if not calls:
        return None, {}
    c = calls[0]
    return c.get("tool_name"), dict(c.get("arguments") or {})


_SWAP_RE = re.compile(r"::swap_(.+?)(?:::|$)")


def swap_pair(raw: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Recover (p_a, p_b) from an id like '...::swap_<p_a>_<p_b>' by matching against gold arg keys."""
    sid = str(raw.get("sample_id") or "")
    m = _SWAP_RE.search(sid)
    if not m:
        return None
    body = m.group(1)
    _, args = gold_call(raw)
    keys = sorted(args.keys(), key=len, reverse=True)
    cands = []
    for a in keys:
        if body.startswith(a + "_"):
            b = body[len(a) + 1:]
            if b in args and b != a:
                cands.append((a, b))
    if len(cands) == 1:
        return cands[0]
    return cands[0] if cands else None


def swapped_gold_args(raw: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Gold arguments with the two swapped parameters exchanged (what the swapped utterance states)."""
    pr = swap_pair(raw)
    if not pr:
        return None
    _, args = gold_call(raw)
    a, b = pr
    out = dict(args)
    out[a], out[b] = args[b], args[a]
    return out


# ----------------------------------------------------------------------------- scoring
def score_one(sample, pred: Dict[str, Any]) -> Dict[str, Any]:
    """The repository's own per-row scorer (ToolCallEvaluator._score_one)."""
    return _EV._score_one(sample, pred, _EV._first_gt(sample))


def gt_schema_of(sample):
    gt = _EV._first_gt(sample)
    if gt is None:
        return None
    sch = next((t for t in (sample.tools or []) if getattr(t, "name", None) == gt.tool_name), None)
    if sch is None and sample.tools:
        sch = sample.tools[0]
    return sch


_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")


def _deep_equal_strict(a: Any, b: Any) -> bool:
    """Same as the repo's _deep_equal, except the 10+-char prefix rule for two strings applies only
    when both strings start with an ISO date (its documented purpose)."""
    if isinstance(a, str) and isinstance(b, str):
        sa, sb = a.strip(), b.strip()
        if sa == sb:
            return True
        if _ISO_DATE.match(sa) and _ISO_DATE.match(sb) and sa[:10] == sb[:10]:
            return sa.startswith(sb) or sb.startswith(sa)
        return False
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_deep_equal_strict(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_deep_equal_strict(a[k], b[k]) for k in a)
    return _deep_equal(a, b)


def payload_equal_with(expected, actual, schema, eq) -> bool:
    """The repository's own payload_equal, with its leaf comparison replaced by `eq` for this call."""
    saved = _evaluator._deep_equal
    _evaluator._deep_equal = eq
    try:
        return bool(_evaluator.payload_equal(expected, actual, schema))
    finally:
        _evaluator._deep_equal = saved


def payload_equal_strict(expected, actual, schema) -> bool:
    return payload_equal_with(expected, actual, schema, _deep_equal_strict)


def unflatten_payload(sample, tool_name: Optional[str], payload: Any) -> Any:
    """Re-nest dotted keys of a predicted payload using the predicted tool's declared object_paths."""
    if not isinstance(payload, dict) or not any("." in str(k) for k in payload):
        return payload
    sch = find_tool_schema(sample, tool_name) if tool_name else None
    op = getattr(sch, "object_paths", None) if sch is not None else None
    if not op:
        return payload
    try:
        return unflatten_args(payload, op, strict=False)
    except Exception:
        return payload


def dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)
