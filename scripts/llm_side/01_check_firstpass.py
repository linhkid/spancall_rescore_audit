"""Sanity check: reproduce the first-pass numbers from tier1_rows.jsonl (read-only)."""
import json
from collections import Counter
P = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/out/tier1_rows.jsonl"
rows = [json.loads(l) for l in open(P, encoding="utf-8")]
SYS = ["ub", "mb", "gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]
LLM = SYS[2:]

def rate(rs, s, key):
    return 100.0 * sum(1 for r in rs if r["sys"][s].get(key)) / max(len(rs), 1)

def line(label, rs, key):
    vals = [rate(rs, s, key) for s in SYS]
    llm = vals[2:]
    print(f"{label:48s} n={len(rs):5d} ub={vals[0]:.1f} mb={vals[1]:.1f} llm={min(llm):.1f}-{max(llm):.1f} | " + " ".join(f"{v:.1f}" for v in llm))

for corpus in ("hermes", "xlam"):
    F = [r for r in rows if r["corpus"] == corpus and r["stratum"] == "F"]
    A = [r for r in rows if r["corpus"] == corpus and r["stratum"] == "A"]
    print("=====", corpus, "F", len(F), "A", len(A))
    line("official", F, "correct")
    line("committed-only", F, "ok")
    line("strict", F, "ok_strict")
    leaked = [r for r in F if r["ctx_has_gold_call"]]
    nonleaked = [r for r in F if not r["ctx_has_gold_call"]]
    clean = [r for r in F if not r["ctx_has_gold_call"] and r["kind"] != "swap"]
    swap = [r for r in F if r["kind"] == "swap"]
    line("leaked committed-only", leaked, "ok")
    line("non-leaked committed-only", nonleaked, "ok")
    line("clean committed-only", clean, "ok")
    line("swap vs benchmark gold", swap, "ok")
    line("swap vs swapped gold", swap, "ok_swapfix")
    print("  leaked by n_recent>0:", Counter((r["n_recent"] > 0, r["ctx_has_gold_call"]) for r in F))
    print("  swap in leaked:", Counter((r["kind"] == "swap", r["ctx_has_gold_call"]) for r in F))
    print("  dup ids F:", sum(1 for r in F if r["dup_id"]), "not first:", sum(1 for r in F if not r["first_of_id"]),
          "| A dup:", sum(1 for r in A if r["dup_id"]), "not first:", sum(1 for r in A if not r["first_of_id"]))
    print("  clean kinds:", Counter(r["kind"] for r in clean), "complexity:", Counter(r["complexity"] for r in clean))
    print("  clean dup:", sum(1 for r in clean if r["dup_id"]), "clean not first:", sum(1 for r in clean if not r["first_of_id"]))
    print("  config:", Counter(r["config"] for r in F))
    print("  clean config:", Counter(r["config"] for r in clean))
