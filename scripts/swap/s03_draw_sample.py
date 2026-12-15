"""Task 2, step 1: draw the seeded random sample of 60 swap rows per corpus from Tier 1 stratum F and
write everything a human reader needs to judge each row.

Sampling rule (exactly as specified): rows = Tier 1 stratum-F rows with kind == 'swap' for the corpus,
sorted by row_idx; a FRESH random.Random(20261215) per corpus; rng.sample(rows, 60).

For orientation only (not used for the label) the pre-swap utterance is reconstructed by undoing the
range exchange with the `swap_negatives` raw-utterance ranges stored in the row's metadata.

Outputs:
  out/swap/sample_rows.jsonl   one object per sampled row (in draw order) with utterance, gold, swapped gold,
                               the two parameters' schema descriptions, the context (Hermes), reconstructed
                               pre-swap utterance
Usage: <python> -I -B s03_draw_sample.py [print_from print_to corpus]
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

AUDIT = Path("/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit")
OUT = AUDIT / "out" / "swap"
SEED = 20261215
N = 60


def it(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def unswap(utt: str, ra, rb):
    """Invert augment._swap_ranges. ra/rb are the two values' ranges in the ORIGINAL utterance."""
    lo, hi = (ra, rb) if ra[0] <= rb[0] else (rb, ra)
    a, b = lo
    c, d = hi
    len_lo, len_hi, mid = b - a, d - c, c - b
    # swapped = orig[:a] + orig[c:d] + orig[b:c] + orig[a:b] + orig[d:]
    s_hi = utt[a:a + len_hi]
    s_mid = utt[a + len_hi:a + len_hi + mid]
    s_lo = utt[a + len_hi + mid:a + len_hi + mid + len_lo]
    return utt[:a] + s_lo + s_mid + s_hi + utt[d:], s_lo, s_hi


def main():
    rows = [json.loads(l) for l in open(AUDIT / "out" / "tier1_rows.jsonl", encoding="utf-8")]
    raw = {s: list(it(AUDIT / "eval_v4" / f"{s}.jsonl")) for s in ("fair_hermes_eval", "fair_xlam_eval")}
    out = []
    for corpus in ("hermes", "xlam"):
        pool = sorted([r for r in rows if r["corpus"] == corpus and r["stratum"] == "F" and r["kind"] == "swap"],
                      key=lambda r: r["row_idx"])
        rng = random.Random(SEED)
        picked = rng.sample(pool, N)
        print(f"[{corpus}] pool={len(pool)} picked={len(picked)} first row_idx={[r['row_idx'] for r in picked[:8]]}")
        for k, r in enumerate(picked):
            rr = raw[r["split"]][r["row_idx"]]
            assert rr["sample_id"] == r["sample_id"]
            pa, pb = r["swap_pair"]
            gt_tool = r["gold_tool"]
            tool = next((t for t in rr["tools"] if t["name"] == gt_tool), None)
            pdesc = {}
            for p in (tool or {}).get("parameters", []):
                if p["name"] in (pa, pb):
                    pdesc[p["name"]] = {"type": p.get("param_type"), "description": p.get("description")}
            sn = (rr.get("metadata") or {}).get("swap_negatives") or {}
            base_utt = None
            try:
                ra = sn[pa]["wrong_span_char"]; rb = sn[pb]["wrong_span_char"]
                base_utt, _, _ = unswap(rr["utterance"], ra, rb)
            except Exception as e:  # noqa: BLE001
                base_utt = f"<could not reconstruct: {e}>"
            out.append({
                "corpus": corpus, "draw_pos": k, "split": r["split"], "row_idx": r["row_idx"], "sample_id": r["sample_id"],
                "utterance": rr["utterance"],
                "reconstructed_pre_swap_utterance": base_utt,
                "gold_tool": gt_tool,
                "tool_description": (tool or {}).get("description"),
                "all_param_names": [p["name"] for p in (tool or {}).get("parameters", [])],
                "swap_pair": [pa, pb],
                "pair_schema": pdesc,
                "gold_args": r["gold_args"],
                "gold_pair": {pa: r["gold_args"].get(pa), pb: r["gold_args"].get(pb)},
                "swapped_pair": {pa: r["gold_args_swapped"].get(pa), pb: r["gold_args_swapped"].get(pb)},
                "gold_args_swapped": r["gold_args_swapped"],
                "ctx_has_gold_call": r["ctx_has_gold_call"],
                "recent_context": rr.get("recent_context") or [],
            })
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "sample_rows.jsonl", "w", encoding="utf-8") as fh:
        for o in out:
            fh.write(json.dumps(o, ensure_ascii=False, default=str) + "\n")
    print("wrote", OUT / "sample_rows.jsonl", len(out))

    if len(sys.argv) >= 4:
        lo, hi, corpus = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
        for o in out:
            if o["corpus"] != corpus or not (lo <= o["draw_pos"] < hi):
                continue
            print(f"\n#{o['draw_pos']:02d} [{o['split']} row {o['row_idx']}] {o['sample_id']}")
            print(f"  UTT : {o['utterance']}")
            print(f"  PRE : {o['reconstructed_pre_swap_utterance']}")
            print(f"  TOOL: {o['gold_tool']} — {str(o['tool_description'])[:160]}")
            for p in o["swap_pair"]:
                d = o["pair_schema"].get(p, {})
                print(f"    param {p} ({d.get('type')}): {str(d.get('description'))[:150]}")
            print(f"  GOLD pair   : {json.dumps(o['gold_pair'], ensure_ascii=False)}")
            print(f"  SWAPPED pair: {json.dumps(o['swapped_pair'], ensure_ascii=False)}")
            others = {k: v for k, v in o['gold_args'].items() if k not in o['swap_pair']}
            print(f"  other gold args: {json.dumps(others, ensure_ascii=False)[:300]}")
            if o["recent_context"]:
                print(f"  CTX (leak={o['ctx_has_gold_call']}):")
                for c in o["recent_context"]:
                    v = str(c.get("value"))
                    print(f"    - {c.get('key')}: {v[:260]}{'...' if len(v) > 260 else ''}")


if __name__ == "__main__":
    main()
