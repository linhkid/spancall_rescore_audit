"""Sanity check: recompute the FIRST-PASS Tier 1 numbers from out/tier1_rows.jsonl with the helpers
used for Tier 2 (t2lib), to confirm the data is loaded and subset the same way.
Writes out/tier2/sanity_tier1_firstpass.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2lib as T

rows = T.load_rows(T.TIER1_ROWS)
LLMS = ["gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]
out = []
def add(corpus, label, sub, key):
    ub = T.rate(sub, "ub", key); mb = T.rate(sub, "mb", key)
    ll = [T.rate(sub, s, key) for s in LLMS]
    rec = {"corpus": corpus, "subset": label, "flag": key, "n": len(sub), "ub_pct": T.pct(ub), "mb_pct": T.pct(mb),
           "llm_min_pct": T.pct(min(ll)), "llm_max_pct": T.pct(max(ll))}
    out.append(rec)
    print(f"{corpus:7s} {label:38s} {key:11s} n={len(sub):5d} ub={rec['ub_pct']:>5s} mb={rec['mb_pct']:>5s} llm={rec['llm_min_pct']}-{rec['llm_max_pct']}")

for corpus in ("hermes", "xlam"):
    F = [r for r in rows if r["corpus"] == corpus and T.is_F(r)]
    add(corpus, "F official", F, "off_correct") if False else None
    # official flag for LLMs is `correct`; for SpanCall the export's by-id flag is off_correct
    ub = sum(1 for r in F if r["sys"]["ub"]["off_correct"]) / len(F); mb = sum(1 for r in F if r["sys"]["mb"]["off_correct"]) / len(F)
    ll = [T.rate(F, s, "correct") for s in LLMS]
    out.append({"corpus": corpus, "subset": "F official", "flag": "off_correct/correct", "n": len(F), "ub_pct": T.pct(ub), "mb_pct": T.pct(mb), "llm_min_pct": T.pct(min(ll)), "llm_max_pct": T.pct(max(ll))})
    print(f"{corpus:7s} {'F official':38s} {'off_correct':11s} n={len(F):5d} ub={T.pct(ub):>5s} mb={T.pct(mb):>5s} llm={T.pct(min(ll))}-{T.pct(max(ll))}")
    add(corpus, "F committed-only", F, "ok")
    add(corpus, "F strict strings", F, "ok_strict")
    if corpus == "hermes":
        add(corpus, "F leaked rows", [r for r in F if T.leaked(r)], "ok")
        add(corpus, "F non-leaked rows", [r for r in F if not T.leaked(r)], "ok")
    add(corpus, "F clean rows", [r for r in F if T.clean(r)], "ok")
    sw = [r for r in F if T.is_swap(r)]
    add(corpus, "F swap rows vs benchmark gold", sw, "ok")
    add(corpus, "F swap rows vs swapped gold", sw, "ok_swapfix")
T.write_csv(T.OUT / "sanity_tier1_firstpass.csv", out)
