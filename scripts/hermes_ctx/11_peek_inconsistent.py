"""Exploration only: show rows where the turn-structure reconstruction is flagged inconsistent,
and the one stratum-A row where my leak flag differs from the per-row table.
Prints truncated strings; nothing from the data is executed.
Usage: <python> -I -B 11_peek_inconsistent.py [max_examples]
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hctx_lib as H  # noqa: E402

MAXN = int(sys.argv[1]) if len(sys.argv) > 1 else 8


def trunc(s, n=260):
    s = str(s).replace("\n", "\\n")
    return s if len(s) <= n else s[:n] + f"...[+{len(s)-n}]"


rows = H.read_jsonl(H.EVAL / "fair_hermes_eval.jsonl")
lr = H.read_jsonl(H.OUT / "leak_rows_tier1.jsonl")


def show(i):
    raw = rows[i]
    r = lr[i]
    print(f"\n--- row {i} {raw['sample_id']} kind={r['kind']} stratum={r['stratum']} seg_ok={r['seg_consistent']} H={r['n_user_turns_total']}")
    for k in ("turn", "reply"):
        for idx, val in H.ctx_rows(raw, k):
            print(f"    {k}_{idx} | {trunc(val)}")
    for c in raw.get("recent_context") or []:
        if H.key_kind(c.get("key"))[0] == "other":
            print(f"    OTHER {c.get('key')} | {trunc(c.get('value'))}")
    print("    UTT |", trunc(raw["utterance"]))
    print("    GOLD |", trunc(json.dumps(raw["ground_truth_calls"][0])))


bad = [r["row_idx"] for r in lr if r["stratum"] == "F" and r["leaked_repo"] and not r["seg_consistent"]]
print("inconsistent leaked F rows:", len(bad))
# quick taxonomy of the inconsistency
tax = Counter()
for i in bad:
    raw = rows[i]
    n_turn = len(H.ctx_rows(raw, "turn"))
    reps = H.ctx_rows(raw, "reply")
    n_call = sum(1 for _, v in reps if "<tool_call>" in v.lower())
    n_text = len(reps) - n_call
    tax[(n_turn, n_call, n_text)] += 1
print("(n_prev_user_turns, n_call_replies, n_text_replies):", dict(tax))
for i in bad[:MAXN]:
    show(i)

print("\n=== table/parser disagreement row 1400")
show(1400)
