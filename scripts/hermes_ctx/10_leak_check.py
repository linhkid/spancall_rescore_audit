"""Task 2: independent check that the gold call is written in the context (Tier 1, fair_hermes_eval).

Reads eval_v4/fair_hermes_eval.jsonl directly (not the per-row table), parses <tool_call> blocks in
reply_i rows with the brace-matching parser in hctx_lib, and compares with the gold call.
Only at the END the flag is compared with tier1_rows.jsonl (cross-check, not an input).

Outputs (out/hermes_ctx/):
  leak_check_tier1.json        all counts
  leak_check_tier1_counts.csv  stratum x config table
  leak_rows_tier1.jsonl        per-row leak flags + reconstructed turn structure (all 1,735 rows)
Usage: <python> -I -B 10_leak_check.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hctx_lib as H  # noqa: E402

sys.path.insert(0, str(H.AUDIT / "scripts"))
import rescore_lib as L  # noqa: E402  (only for the repository's _deep_equal)

SPLIT = "fair_hermes_eval"


def main():
    rows = H.read_jsonl(H.EVAL / f"{SPLIT}.jsonl")
    print("rows:", len(rows))
    per_row = []
    for i, raw in enumerate(rows):
        info = H.leak_info(raw, deep_equal=L._deep_equal)
        seg = H.segment(raw)
        gt_tool, gt_args = H.gold_of(raw)
        md = raw.get("metadata") or {}
        calls = info.pop("calls")
        # which user turn does the gold call follow?
        gold_owner = None
        if info["gold_reply_idx"] is not None:
            reply_idx_sorted = [idx for idx, _ in H.ctx_rows(raw, "reply")]
            pos = reply_idx_sorted.index(info["gold_reply_idx"])
            gold_owner = seg["owners"][pos] if pos < len(seg["owners"]) else None
        # last <tool_call> reply that follows the final utterance (the conversation's own answer to it)
        reply_vals = H.ctx_rows(raw, "reply")
        tail_calls = []
        for pos, (idx, val) in enumerate(reply_vals):
            if pos < len(seg["owners"]) and seg["owners"][pos] == seg["H"] - 1:
                tail_calls.extend(H.tool_calls_in(val))
        rec = {
            "row_idx": i,
            "sample_id": raw["sample_id"],
            "stratum": str(raw.get("stratum")),
            "config": md.get("config"),
            "kind": H.kind_of(raw),
            **info,
            "n_user_turns_total": seg["H"],
            "seg_consistent": seg["consistent"],
            "gold_follows_user_turn": gold_owner,                       # 0-based; H-1 = final utterance
            "gold_follows_final_utterance": (gold_owner == seg["H"] - 1) if gold_owner is not None else None,
            "n_calls_after_final_utterance_in_ctx": len(tail_calls),
            "final_utt_call_in_ctx": ([{"name": n, "args": a} for n, a in tail_calls] or None),
            "ctx_call_names": [c["name"] for c in calls],
        }
        per_row.append(rec)

    # ------------------------------------------------------------------ counts
    def block(rs):
        n = len(rs)
        c = lambda f: sum(1 for r in rs if f(r))  # noqa: E731
        return {
            "n_rows": n,
            "n_with_any_context": c(lambda r: r["n_ctx_rows"] > 0),
            "n_with_reply_rows": c(lambda r: r["n_reply_rows"] > 0),
            "n_with_tool_call_tag_in_reply": c(lambda r: r["has_tool_call_tag"]),
            "n_ctx_call_same_tool_as_gold": c(lambda r: r["same_tool_call"]),
            "n_leaked_strict": c(lambda r: r["leaked_strict"]),
            "n_leaked_repo_deep_equal": c(lambda r: r["leaked_repo"]),
            "n_leaked_verbatim_text": c(lambda r: r["leaked_verbatim_text"]),
            "n_leaked_after_marker_strip": c(lambda r: r["leaked_after_marker_strip"]),
            "n_reply_context_not_leaked_even_after_marker_strip": c(lambda r: r["n_reply_rows"] > 0 and not r["leaked_after_marker_strip"]),
            "n_gold_is_first_call_in_ctx": c(lambda r: r["gold_is_first_ctx_call"]),
            "n_unparsed_tool_call_blocks": sum(r["n_unparsed_calls"] for r in rs),
            "n_context_but_not_leaked": c(lambda r: r["n_ctx_rows"] > 0 and not r["leaked_repo"]),
            "n_turn_reply_context_but_not_leaked": c(lambda r: (r["n_turn_rows"] + r["n_reply_rows"]) > 0 and not r["leaked_repo"]),
        }

    out = {"split": SPLIT, "n_rows": len(per_row), "by_stratum": {}, "by_stratum_config": {}, "by_stratum_kind": {}}
    table = []
    for st in ("F", "A"):
        rs = [r for r in per_row if r["stratum"] == st]
        out["by_stratum"][st] = block(rs)
        table.append({"stratum": st, "config": "ALL", **block(rs)})
        for cfg in sorted({r["config"] for r in rs}):
            b = block([r for r in rs if r["config"] == cfg])
            out["by_stratum_config"][f"{st}|{cfg}"] = b
            table.append({"stratum": st, "config": cfg, **b})
        for kd in sorted({r["kind"] for r in rs}):
            out["by_stratum_kind"][f"{st}|{kd}"] = block([r for r in rs if r["kind"] == kd])

    # ------------------------------------------------------------------ structure of the leaked F rows
    leakF = [r for r in per_row if r["stratum"] == "F" and r["leaked_repo"]]
    out["leaked_F_structure"] = {
        "n": len(leakF),
        "n_strict_vs_repo_disagree": sum(1 for r in per_row if r["leaked_strict"] != r["leaked_repo"]),
        "segmentation_consistent": sum(1 for r in leakF if r["seg_consistent"]),
        "conversation_ends_on_user_turn(no text reply after an earlier turn's call)": sum(1 for r in leakF if not r["seg_consistent"]),
        "gold_reply_idx": dict(sorted(Counter(r["gold_reply_idx"] for r in leakF).items())),
        "n_user_turns_total": dict(sorted(Counter(r["n_user_turns_total"] for r in leakF).items())),
        "gold_follows_user_turn": dict(sorted(Counter(str(r["gold_follows_user_turn"]) for r in leakF).items())),
        "gold_follows_final_utterance": dict(Counter(str(r["gold_follows_final_utterance"]) for r in leakF)),
        "n_ctx_calls": dict(sorted(Counter(r["n_ctx_calls"] for r in leakF).items())),
        "n_calls_after_final_utterance_in_ctx": dict(sorted(Counter(r["n_calls_after_final_utterance_in_ctx"] for r in leakF).items())),
        "kind": dict(Counter(r["kind"] for r in leakF)),
        "config": dict(Counter(r["config"] for r in leakF)),
        "distinct_sample_ids": len({r["sample_id"] for r in leakF}),
        "distinct_source_conversations": len({"::".join(r["sample_id"].split("::")[:2]) for r in leakF}),
    }

    # ------------------------------------------------------------------ cross-check vs the per-row table
    t1 = [r for r in H.read_jsonl(H.AUDIT / "out" / "tier1_rows.jsonl") if r["split"] == SPLIT]
    assert len(t1) == len(per_row) and all(a["sample_id"] == b["sample_id"] for a, b in zip(t1, per_row))
    dis = [(a["row_idx"], a["sample_id"]) for a, b in zip(t1, per_row) if bool(a["ctx_has_gold_call"]) != bool(b["leaked_repo"])]
    dis_strict = [(a["row_idx"], a["sample_id"]) for a, b in zip(t1, per_row) if bool(a["ctx_has_gold_call"]) != bool(b["leaked_strict"])]
    out["crosscheck_vs_tier1_rows"] = {
        "n_rows_compared": len(t1),
        "n_disagree_repo_deep_equal": len(dis),
        "n_disagree_strict": len(dis_strict),
        "examples_disagree_strict": dis_strict[:10],
        "kind_field_agrees": sum(1 for a, b in zip(t1, per_row) if a["kind"] == b["kind"]),
        "stratum_field_agrees": sum(1 for a, b in zip(t1, per_row) if a["stratum"] == b["stratum"]),
    }

    H.write_json(H.OUT / "leak_check_tier1.json", out)
    H.write_csv(H.OUT / "leak_check_tier1_counts.csv", table)
    with open(H.OUT / "leak_rows_tier1.jsonl", "w", encoding="utf-8") as fh:
        for r in per_row:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")

    # ------------------------------------------------------------------ print
    for row in table:
        print({k: row[k] for k in ("stratum", "config", "n_rows", "n_with_any_context", "n_with_reply_rows",
                                   "n_with_tool_call_tag_in_reply", "n_ctx_call_same_tool_as_gold", "n_leaked_strict",
                                   "n_leaked_repo_deep_equal", "n_leaked_verbatim_text", "n_leaked_after_marker_strip",
                                   "n_reply_context_not_leaked_even_after_marker_strip", "n_gold_is_first_call_in_ctx",
                                   "n_turn_reply_context_but_not_leaked", "n_unparsed_tool_call_blocks")})
    print("by stratum|kind:")
    for k, b in out["by_stratum_kind"].items():
        print("  ", k, {x: b[x] for x in ("n_rows", "n_with_any_context", "n_leaked_strict", "n_leaked_repo_deep_equal")})
    print("leaked F structure:", json.dumps(out["leaked_F_structure"], indent=1))
    print("crosscheck:", json.dumps(out["crosscheck_vs_tier1_rows"], indent=1))


if __name__ == "__main__":
    main()
