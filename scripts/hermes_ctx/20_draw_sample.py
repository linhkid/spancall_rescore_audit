"""Task 3 (step 1): draw the seeded sample of 100 leaked stratum-F rows and write a reading dump.

Population: fair_hermes_eval stratum-F rows whose context contains the gold call (my independent
flag from 10_leak_check.py; identical to the per-row table's ctx_has_gold_call on stratum F),
sorted by row_idx.  Sample: random.Random(20261215).sample(population, 100).

The dump shows ONLY the benchmark input and gold (no system predictions), so that the labels are
assigned blind to what any system answered. Context rows are printed in conversation order
(earlier user turn, then the assistant turns that followed it), reconstructed from the key indices.

Outputs (out/hermes_ctx/):
  sample100_ids.json     the drawn rows in draw order
  sample100_dump.txt     reading aid
Usage: <python> -I -B 20_draw_sample.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hctx_lib as H  # noqa: E402

SEED = 20261215
N = 100


def one_line(s, n=700):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n] + f" ...[+{len(s) - n} chars]"


def main():
    rows = H.read_jsonl(H.EVAL / "fair_hermes_eval.jsonl")
    lr = H.read_jsonl(H.OUT / "leak_rows_tier1.jsonl")
    pop = sorted([r["row_idx"] for r in lr if r["stratum"] == "F" and r["leaked_repo"]])
    assert len(pop) == 944, len(pop)
    rng = random.Random(SEED)
    drawn = rng.sample(pop, N)
    H.write_json(H.OUT / "sample100_ids.json", {
        "seed": SEED, "population": "fair_hermes_eval stratum F, gold call in context (n=944), sorted by row_idx",
        "method": "random.Random(20261215).sample(population, 100)",
        "rows": [{"draw_pos": k, "row_idx": i, "sample_id": rows[i]["sample_id"]} for k, i in enumerate(drawn)],
    })
    lines = []
    for k, i in enumerate(drawn):
        raw = rows[i]
        seg = H.segment(raw)
        turns = H.ctx_rows(raw, "turn")
        replies = H.ctx_rows(raw, "reply")
        lines.append(f"##### [{k}] row_idx={i} kind={H.kind_of(raw)} id={raw['sample_id']}")
        lines.append(f"tools: {[t.get('name') for t in raw.get('tools') or []]}")
        # conversation order
        for h in range(seg["H"]):
            if h < len(turns):
                lines.append(f"  USER turn_{turns[h][0]}: {one_line(turns[h][1])}")
            else:
                lines.append(f"  >>> LAST USER UTTERANCE: {one_line(raw['utterance'])}")
            for pos, (idx, val) in enumerate(replies):
                if pos < len(seg["owners"]) and seg["owners"][pos] == h:
                    lines.append(f"      ASSISTANT reply_{idx}: {one_line(val)}")
        g = raw["ground_truth_calls"][0]
        lines.append(f"  GOLD: {g['tool_name']} {json.dumps(g['arguments'], ensure_ascii=False)}")
        lines.append("")
    (H.OUT / "sample100_dump.txt").write_text("\n".join(lines), encoding="utf-8")
    print("population", len(pop), "drawn", len(drawn), "distinct", len(set(drawn)))
    print("first 10 drawn row_idx:", drawn[:10])
    print("kinds in sample:", {kd: sum(1 for i in drawn if H.kind_of(rows[i]) == kd) for kd in ("natural", "shuffle", "case", "swap")})
    print("lines:", len(lines))


if __name__ == "__main__":
    main()
