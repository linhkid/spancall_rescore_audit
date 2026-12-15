import json, sys
from collections import Counter, defaultdict
rows=[json.loads(l) for l in open(sys.argv[1])]
SYS=["ub","mb","gemma_nr","gemma_r","gptoss_low","gptoss_r","qwen_nr","qwen_r"]
def rate(rs, name, key):
    return sum(1 for r in rs if r["sys"][name].get(key)) / max(len(rs),1)
for corpus in ("hermes","xlam"):
    R=[r for r in rows if r["corpus"]==corpus]
    F=[r for r in R if r["stratum"]=="F"]; A=[r for r in R if r["stratum"]=="A"]
    print(f"\n===== {corpus}: rows={len(R)} F={len(F)} A={len(A)} | F kinds={dict(Counter(r['kind'] for r in F))} | A kinds={dict(Counter(r['kind'] for r in A))} | A cohorts={dict(Counter(r['cohort'] for r in A))}")
    sw=[r for r in F if r["kind"]=="swap"]
    print(f"   swap rows={len(sw)} with recovered pair={sum(1 for r in sw if r['swap_pair'])} | dup-id F rows={sum(1 for r in F if r['dup_id'])}")
    hdr=f"   {'subset':34s} {'n':>5s} " + " ".join(f"{s:>10s}" for s in SYS)
    def line(label, rs, key="ok"):
        print(f"   {label:34s} {len(rs):5d} " + " ".join(f"{100*rate(rs,s,key):10.1f}" for s in SYS))
    print(hdr)
    line("F official exact_F (correct)", F, "correct")
    line("F committed-only (ok)", F, "ok")
    line("F committed + strict strings", F, "ok_strict")
    for k in ("natural","shuffle","case","swap"):
        line(f"F kind={k} committed", [r for r in F if r["kind"]==k], "ok")
    line("F swap rows vs SWAPPED gold", sw, "ok_swapfix")
    nonsw=[r for r in F if r["kind"]!="swap"]
    line("F non-swap committed", nonsw, "ok")
    # corrected: non-swap rows official gold + swap rows swapped gold
    def corr(rs, name):
        return sum(1 for r in rs if (r["sys"][name].get("ok_swapfix") if r["kind"]=="swap" else r["sys"][name]["ok"]))/max(len(rs),1)
    print(f"   {'F all, swap gold corrected':34s} {len(F):5d} " + " ".join(f"{100*corr(F,s):10.1f}" for s in SYS))
    line("F hit rate", F, "hit")
    line("A commit rate (false_hit_A)", A, "hit")
    line("A correct call (ok)", A, "ok")
    if corpus=="hermes":
        for cfg in sorted(set(r["config"] for r in F)):
            line(f"F config={cfg}", [r for r in F if r["config"]==cfg], "ok")
        line("F single-turn (no recent ctx)", [r for r in F if r["n_recent"]==0], "ok")
        line("F multi-turn (has recent ctx)", [r for r in F if r["n_recent"]>0], "ok")
        line("F ctx has GOLD call (exact)", [r for r in F if r["ctx_has_gold_call"]], "ok")
        line("F ctx has same-tool call", [r for r in F if r["ctx_has_same_tool_call"]], "ok")
        line("F ctx has NO gold call", [r for r in F if not r["ctx_has_gold_call"]], "ok")
        line("F no gold call in ctx, non-swap", [r for r in F if not r["ctx_has_gold_call"] and r["kind"]!="swap"], "ok")
        line("  ..hit rate on ctx-gold rows", [r for r in F if r["ctx_has_gold_call"]], "hit")
