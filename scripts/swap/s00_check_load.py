"""Step 0: load tier1_rows.jsonl and reproduce the first-pass numbers given in the task
(so we know we read the table the same way). Prints only; writes out/swap/s00_firstpass_check.json.

Usage: <python> -I -B s00_check_load.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

AUDIT = Path("/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit")
OUT = AUDIT / "out" / "swap"
SYS = ["ub", "mb", "gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]
LLMS = SYS[2:]


def load_rows():
    return [json.loads(l) for l in open(AUDIT / "out" / "tier1_rows.jsonl", encoding="utf-8")]


def rate(rs, name, key):
    return sum(1 for r in rs if r["sys"][name].get(key)) / max(len(rs), 1)


def main():
    rows = load_rows()
    out = {}
    for corpus in ("hermes", "xlam"):
        R = [r for r in rows if r["corpus"] == corpus]
        F = [r for r in R if r["stratum"] == "F"]
        A = [r for r in R if r["stratum"] == "A"]
        sw = [r for r in F if r["kind"] == "swap"]
        leaked = [r for r in F if r["ctx_has_gold_call"]]
        clean = [r for r in F if r["kind"] != "swap" and not r["ctx_has_gold_call"]]
        print(f"\n== {corpus}: rows={len(R)} F={len(F)} A={len(A)} kindsF={dict(Counter(r['kind'] for r in F))} "
              f"kindsA={dict(Counter(r['kind'] for r in A))}")
        print(f"   swap={len(sw)} leaked={len(leaked)} clean={len(clean)} dup_id_rows={sum(1 for r in R if r['dup_id'])} "
              f"dup_ids={len(set(r['sample_id'] for r in R if r['dup_id']))} swap&leaked={sum(1 for r in sw if r['ctx_has_gold_call'])}")
        print(f"   swap rows w/ pair recovered={sum(1 for r in sw if r['swap_pair'])}; aug_chains of swap rows={dict(Counter(tuple(r['aug_chain']) for r in sw))}")

        def line(label, rs, key):
            vals = {s: round(100 * rate(rs, s, key), 1) for s in SYS}
            llm = [vals[s] for s in LLMS]
            print(f"   {label:40s} n={len(rs):5d} ub={vals['ub']:5.1f} mb={vals['mb']:5.1f} llm={min(llm):.1f}-{max(llm):.1f}")
            out[f"{corpus}|{label}"] = {"n": len(rs), **vals}

        line("F official", F, "correct")
        line("F committed-only", F, "ok")
        line("F strict", F, "ok_strict")
        line("F leaked committed-only", leaked, "ok")
        line("F non-leaked committed-only", [r for r in F if not r["ctx_has_gold_call"]], "ok")
        line("F clean committed-only", clean, "ok")
        line("F swap rows vs benchmark gold", sw, "ok")
        line("F swap rows vs swapped gold", sw, "ok_swapfix")
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "s00_firstpass_check.json", "w"), indent=1)
    print("\nwrote", OUT / "s00_firstpass_check.json")


if __name__ == "__main__":
    main()
