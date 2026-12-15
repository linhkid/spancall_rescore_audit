"""Prepare a compact per-row table for the selective-prediction / routing analysis.

Input : out/tier1_rows.jsonl (validated per-row table), stored SpanCall prediction files (read-only)
Output: out/selective/rows_compact.jsonl  (one row per Tier-1 eval row; only the fields this analysis uses)
        out/selective/prep_checks.json    (row-set sizes, mapping checks)

Adds to the validated table:
  * off_conf / off_margin : SpanCall confidence / joint margin under the export's by-id mapping (last row wins
    for duplicated ids) -- needed to threshold the *official* router composition.
  * tool_prob            : H1 tool probability stored in calls[0] (supplementary signal).
  * agree_strict / agree_loose : two-encoder agreement (both committed, same tool, equal payload);
    strict = canonical-JSON equality, loose = the repository's _deep_equal on the two payloads.
Usage: <python> -I -B 01_prep_rows.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts")
import rescore_lib as L  # noqa: E402

OUT = L.OUT / "selective"
OUT.mkdir(parents=True, exist_ok=True)
SC = ["ub", "mb"]
LLMS = ["gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]


def canon(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, default=str)


def main():
    rows = [json.loads(l) for l in open(L.OUT / "tier1_rows.jsonl", encoding="utf-8")]
    # raw SpanCall prediction rows, file order + by-id (last wins)
    raw_rows = {}
    raw_by_id = {}
    for split in L.TIER1:
        for k in SC:
            pr = L.sc_pred_rows(k, split)
            raw_rows[(split, k)] = pr
            raw_by_id[(split, k)] = {str(r["sample_id"]): r for r in pr}

    checks = Counter()
    out_rows = []
    for r in rows:
        split, i, sid = r["split"], r["row_idx"], r["sample_id"]
        o = {
            "split": split, "corpus": r["corpus"], "row_idx": i, "sample_id": sid, "root": r["root"],
            "dup_id": r["dup_id"], "first_of_id": r["first_of_id"], "stratum": r["stratum"], "kind": r["kind"],
            "complexity": r["complexity"], "config": r["config"], "n_tools": r["n_tools"], "n_recent": r["n_recent"],
            "leaked": bool(r["ctx_has_gold_call"]),
        }
        o["clean_F"] = bool(r["stratum"] == "F" and r["kind"] != "swap" and not r["ctx_has_gold_call"])
        o["clean_A"] = bool(r["stratum"] == "A" and r["kind"] != "r7" and not r["ctx_has_gold_call"])
        o["clean_all"] = bool(o["clean_F"] or o["clean_A"])
        o["all_F"] = bool(r["stratum"] == "F")
        o["nonleaked_F"] = bool(r["stratum"] == "F" and not r["ctx_has_gold_call"])  # clean_F + non-leaked swap rows
        for k in SC:
            s = r["sys"][k]
            p_row = raw_rows[(split, k)][i]
            p_off = raw_by_id[(split, k)][sid]
            assert str(p_row["sample_id"]) == sid
            # mapping checks against the validated table
            checks[f"{k}:row_hit_matches"] += int(bool(p_row.get("hit")) == s["hit"])
            checks[f"{k}:off_hit_matches"] += int(bool(p_off.get("hit")) == s["off_hit"])
            checks[f"{k}:row_conf_matches"] += int(p_row.get("confidence") == s["conf"])
            calls = p_row.get("calls") or []
            tp = calls[0].get("tool_prob") if calls and isinstance(calls[0], dict) else None
            swap = r["kind"] == "swap"
            o[k] = {
                "hit": bool(s["hit"]), "conf": s["conf"], "margin": s["margin"], "tool_prob": tp,
                "status": s["status"], "reason": (str(s["reason"]).split(":")[0] if s["reason"] else None),
                "has_payload": s["payload"] is not None,
                "correct": bool(s["correct"]), "ok": bool(s["ok"]), "ok_strict": bool(s["ok_strict"]),
                # swap-fixed variants (only differ on swap rows)
                "ok_swapfix": bool(s["ok_swapfix"]) if swap else bool(s["ok"]),
                "ok_swapfix_strict": bool(s["ok_swapfix_strict"]) if swap else bool(s["ok_strict"]),
                "rs_gate": bool(s["rs_gate"]),
                "off_hit": bool(s["off_hit"]), "off_correct": bool(s["off_correct"]), "off_rs_gate": bool(s["off_rs_gate"]),
                "off_conf": p_off.get("confidence"), "off_margin": p_off.get("joint_margin"),
            }
        for m in LLMS:
            s = r["sys"][m]
            swap = r["kind"] == "swap"
            o[m] = {
                "hit": bool(s["hit"]), "correct": bool(s["correct"]), "ok": bool(s["ok"]), "ok_strict": bool(s["ok_strict"]),
                "ok_unflat": bool(s["ok_unflat"]),
                "ok_swapfix": bool(s["ok_swapfix"]) if swap else bool(s["ok"]),
                "ok_swapfix_strict": bool(s["ok_swapfix_strict"]) if swap else bool(s["ok_strict"]),
                "tok_in": int(s["tok_in"] or 0), "tok_out": int(s["tok_out"] or 0),
            }
        ub, mb = r["sys"]["ub"], r["sys"]["mb"]
        both = bool(ub["hit"] and mb["hit"] and ub["tool"] == mb["tool"])
        o["agree_strict"] = bool(both and canon(ub["payload"]) == canon(mb["payload"]))
        o["agree_loose"] = bool(both and L._deep_equal(ub["payload"], mb["payload"]))
        o["both_hit"] = bool(ub["hit"] and mb["hit"])
        o["both_hit_same_tool"] = both
        out_rows.append(o)

    with open(OUT / "rows_compact.jsonl", "w", encoding="utf-8") as fh:
        for o in out_rows:
            fh.write(json.dumps(o, ensure_ascii=False) + "\n")

    # ---- summary of row sets and checks
    summ = {"n_rows": len(out_rows), "mapping_checks": dict(checks), "row_sets": {}}
    for corpus in ("hermes", "xlam"):
        R = [o for o in out_rows if o["corpus"] == corpus]
        d = {}
        for rs in ("clean_F", "clean_A", "clean_all", "all_F", "nonleaked_F"):
            S = [o for o in R if o[rs]]
            d[rs] = {
                "n": len(S), "n_first_of_id": sum(1 for o in S if o["first_of_id"]),
                "n_dup_id_rows": sum(1 for o in S if o["dup_id"]), "n_roots": len(set(o["root"] for o in S)),
                "kinds": dict(Counter(o["kind"] for o in S)),
                "agree_strict": sum(1 for o in S if o["agree_strict"]), "agree_loose": sum(1 for o in S if o["agree_loose"]),
                "both_hit": sum(1 for o in S if o["both_hit"]), "both_hit_same_tool": sum(1 for o in S if o["both_hit_same_tool"]),
            }
        summ["row_sets"][corpus] = d
    json.dump(summ, open(OUT / "prep_checks.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
