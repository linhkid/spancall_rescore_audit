"""Task 1: what does the repository's swap augmentation do to the utterance and to the gold?

(a) Executes the repository's own DataAugmenter (unmodified, imported read-only) on the unit test's
    sample ("Move from paris to london please.") and on a second hand-made numeric sample, and records
    utterance / gold before and after.
(b) Instruments the identity test used in `_swap_variants`
        v.ground_truth_calls = [replace(g, arguments=args) if g is gt else g for g in v.ground_truth_calls]
    by checking, on the same objects the function sees, whether any element of the copy made by
    `_copy_for_aug` is the original `gt` object (`g is gt`).
(c) Data check on every swap row of the two Tier 1 files and of every raw split: compare the swap row with
    its base row (same id without the '::swap_<a>_<b>' suffix) wherever the base row is present in the same
    raw file: is the utterance different, and is the gold identical to the base gold / equal to the base gold
    with the two values exchanged?

Nothing is written to the repository. Output: out/swap/t1_code_behaviour.json
Usage: <python> -I -B s02_code_behaviour.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts")
import rescore_lib as L  # noqa: E402

from spancall.data import augment as AUG  # noqa: E402
from spancall.data.align import ReverseAligner  # noqa: E402
from spancall.data.schema import GroundTruthCall, ParameterSchema, Stratum, ToolDefinition, UnifiedSample  # noqa: E402

OUT = L.OUT / "swap"
OUT.mkdir(parents=True, exist_ok=True)


def _p(name, ptype="string"):
    return ParameterSchema(name=name, description="d", param_type=ptype, required=True, enum=None, items_type=None)


def demo(sid, utterance, tool, params, args):
    s = UnifiedSample(
        sample_id=sid, source_dataset="test", utterance=utterance,
        tools=[ToolDefinition(name=tool, description="d", parameters=params)],
        ground_truth_calls=[GroundTruthCall(tool_name=tool, arguments=dict(args))],
        recent_context=[],
    )
    base = ReverseAligner().align(s)
    augs = [a for a in AUG.DataAugmenter(seed=7).augment(base) if a.metadata.get("aug_type") == "swap_f"]
    # identity check on the same construction the function uses
    gt = base.ground_truth_calls[0]
    copy = AUG._copy_for_aug(base, aug_type="swap_f")
    any_identical = any(g is gt for g in copy.ground_truth_calls)
    any_equal = any(g == gt for g in copy.ground_truth_calls)
    rec = {
        "base_utterance": base.utterance,
        "base_gold": dict(base.ground_truth_calls[0].arguments),
        "base_stratum": str(base.stratum),
        "n_swap_variants": len(augs),
        "copy_for_aug__any_gold_object_IS_original": any_identical,
        "copy_for_aug__any_gold_object_EQUALS_original": any_equal,
        "variants": [],
    }
    for v in augs:
        rec["variants"].append({
            "sample_id": v.sample_id,
            "utterance": v.utterance,
            "gold": dict(v.ground_truth_calls[0].arguments),
            "gold_identical_to_base_gold": dict(v.ground_truth_calls[0].arguments) == dict(base.ground_truth_calls[0].arguments),
            "utterance_changed": v.utterance != base.utterance,
            "stratum": str(v.stratum),
            "swap_negatives": v.metadata.get("swap_negatives"),
        })
    return rec


def it(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def base_id_of(sid):
    i = sid.find("::swap_")
    return sid[:i] if i >= 0 else None


def swap_tail(sid):
    """text after '::swap_<a>_<b>' (e.g. '', '::case', '::r7')"""
    i = sid.find("::swap_")
    rest = sid[i + 2:]
    j = rest.find("::")
    return "" if j < 0 else rest[j:]


def data_check(path):
    """For each swap-derived row in `path`, compare to its base row if present in the same file."""
    rows = list(it(path))
    by_id = {}
    for r in rows:
        by_id.setdefault(str(r["sample_id"]), r)
    c = Counter()
    for r in rows:
        sid = str(r["sample_id"])
        if "::swap_" not in sid:
            continue
        tail = swap_tail(sid)
        c[f"swap_derived_rows{tail or '::(plain)'}"] += 1
        if tail:
            continue  # only plain swap rows are compared to their base
        c["plain_swap_rows"] += 1
        b = by_id.get(base_id_of(sid))
        if b is None:
            c["plain_swap_rows_base_absent_in_file"] += 1
            continue
        c["plain_swap_rows_with_base_in_file"] += 1
        gt_tool, g = L.gold_call(r)
        _, gb = L.gold_call(b)
        pr = L.swap_pair(r)
        c["utterance_differs_from_base"] += int(r["utterance"] != b["utterance"])
        same = (g == gb)
        c["gold_identical_to_base_gold"] += int(same)
        if pr:
            a_, b_ = pr
            exch = dict(gb)
            if a_ in gb and b_ in gb:
                exch[a_], exch[b_] = gb[b_], gb[a_]
                c["gold_equals_base_gold_with_values_exchanged"] += int(g == exch and g != gb)
                c["pair_values_equal_in_base_gold"] += int(L._deep_equal(gb[a_], gb[b_]))
        else:
            c["pair_not_recovered"] += 1
    return {"rows": len(rows), **dict(sorted(c.items()))}


def main():
    res = {"code": {}, "data": {}}
    res["code"]["unit_test_sample"] = demo(
        "move-1", "Move from paris to london please.", "move", [_p("origin"), _p("dest")],
        {"origin": "paris", "dest": "london"})
    res["code"]["numeric_sample"] = demo(
        "num-1", "Convert 250 dollars over 12 months please.", "plan", [_p("amount", "integer"), _p("months", "integer")],
        {"amount": 250, "months": 12})
    for k, v in res["code"].items():
        print(f"\n[{k}]")
        print(json.dumps(v, indent=1, ensure_ascii=False, default=str))

    files = {f"eval_v4/{s}": L.EVAL / f"{s}.jsonl" for s in L.TIER1}
    for f in sorted((L.AUDIT / "raw_jsonl").glob("*.jsonl")):
        files[f"raw_jsonl/{f.stem}"] = f
    for name, path in files.items():
        res["data"][name] = data_check(path)
        print(f"\n[{name}] {json.dumps(res['data'][name])}")
    json.dump(res, open(OUT / "t1_code_behaviour.json", "w"), indent=1, ensure_ascii=False, default=str)
    print("\nwrote", OUT / "t1_code_behaviour.json")


if __name__ == "__main__":
    main()
