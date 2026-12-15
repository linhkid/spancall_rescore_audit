"""Exploration only: (a) the inconsistent-structure rows that are not the simple (1 call, 0 text) pattern,
(b) stratum-A rows that have turn/reply context but are not flagged leaked, (c) leaked F rows whose
gold call text is not verbatim-canonical. Prints truncated strings; nothing from the data is executed.
Usage: <python> -I -B 12_peek_more.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hctx_lib as H  # noqa: E402


def trunc(s, n=240):
    s = str(s).replace("\n", "\\n")
    return s if len(s) <= n else s[:n] + f"...[+{len(s)-n}]"


rows = H.read_jsonl(H.EVAL / "fair_hermes_eval.jsonl")
lr = H.read_jsonl(H.OUT / "leak_rows_tier1.jsonl")


def show(i):
    raw = rows[i]
    r = lr[i]
    md = raw.get("metadata") or {}
    print(f"\n--- row {i} {raw['sample_id']} kind={r['kind']} stratum={r['stratum']} seg_ok={r['seg_consistent']} H={r['n_user_turns_total']} "
          f"inj={md.get('injected_marker')} target={md.get('injection_target')}")
    for k in ("turn", "reply"):
        for idx, val in H.ctx_rows(raw, k):
            print(f"    {k}_{idx} | {trunc(val)}")
    for c in raw.get("recent_context") or []:
        if H.key_kind(c.get("key"))[0] == "other":
            print(f"    OTHER {c.get('key')} | {trunc(c.get('value'))}")
    print("    UTT |", trunc(raw["utterance"]))
    print("    GOLD |", trunc(json.dumps(raw["ground_truth_calls"][0])))


print("=== (a) inconsistent leaked-F rows other than the (1 prev turn, 1 call, 0 text) pattern")
for r in lr:
    if r["stratum"] == "F" and r["leaked_repo"] and not r["seg_consistent"]:
        raw = rows[r["row_idx"]]
        reps = H.ctx_rows(raw, "reply")
        n_call = sum(1 for _, v in reps if "<tool_call>" in v.lower())
        if not (len(H.ctx_rows(raw, "turn")) == 1 and n_call == 1 and len(reps) == 1):
            show(r["row_idx"])

print("\n=== (b) stratum-A rows with turn/reply context, not leaked")
for r in lr:
    if r["stratum"] == "A" and (r["n_turn_rows"] + r["n_reply_rows"]) > 0 and not r["leaked_repo"]:
        show(r["row_idx"])

print("\n=== (c) leaked F rows without verbatim canonical text (first 4)")
n = 0
for r in lr:
    if r["stratum"] == "F" and r["leaked_repo"] and not r["leaked_verbatim_text"]:
        show(r["row_idx"])
        n += 1
        if n >= 4:
            break
