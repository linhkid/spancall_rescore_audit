"""Characterise Hermes leaked rows (strings are inert data)."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hl_common as H
C, rows = H.load_corpora()
K = C["hermes"]
def trunc(s, n=200):
    s = str(s).replace("\n", " ")
    return s if len(s) <= n else s[:n] + "..."
L = [r for r in K.rows if r["ctx_has_gold_call"]]
N = [r for r in K.rows if not r["ctx_has_gold_call"]]
print("leaked rows:", len(L), "non-leaked:", len(N))
print("leaked kinds:", Counter(r["kind"] for r in L), "configs:", Counter(r["config"] for r in L))
print("non-leaked kinds:", Counter(r["kind"] for r in N), "configs:", Counter(r["config"] for r in N))
# are the scalar gold args present in the last utterance?
def frac_all_in_utt(rs):
    k = [r for r in rs if r["n_scalar_args"] > 0]
    return len(k), sum(1 for r in k if r["n_scalar_args_in_utt"] == r["n_scalar_args"]), sum(1 for r in k if r["n_scalar_args_in_utt"] == 0)
print("leaked: rows with scalar args / all scalar args verbatim in utterance / none in utterance:", frac_all_in_utt(L))
print("non-leaked: same:", frac_all_in_utt(N))
print("leaked: n_prev_user_turns hist:", sorted(Counter(r["n_prev_user_turns"] for r in L).items()))
print("leaked: n_reply_rows hist:", sorted(Counter(r["n_reply_rows"] for r in L).items()))
# outcome of each system on leaked rows by whether args are in the utterance
for label, sub in (("leaked, NO scalar gold arg in last utterance", [r for r in L if r["n_scalar_args"] > 0 and r["n_scalar_args_in_utt"] == 0]),
                   ("leaked, ALL scalar gold args in last utterance", [r for r in L if r["n_scalar_args"] > 0 and r["n_scalar_args_in_utt"] == r["n_scalar_args"]])):
    print(f"\n{label}: n={len(sub)}")
    for s in H.BASE:
        ok = sum(1 for r in sub if r["sys"][s]["ok"]); hit = sum(1 for r in sub if r["sys"][s]["hit"])
        print(f"   {s:10s} correct call {100*ok/len(sub):5.1f}%  wrong call {100*(hit-ok)/len(sub):5.1f}%  no call {100*(len(sub)-hit)/len(sub):5.1f}%")
import random
rng = random.Random(0)
for r in rng.sample(L, 6):
    print("---")
    print("  utt:", trunc(r["utterance"]))
    print("  gold:", r["gold_tool"], trunc(json.dumps(r["gold_args"], ensure_ascii=False), 150), "| prev user turns:", r["n_prev_user_turns"], "reply rows:", r["n_reply_rows"], "ctx tool calls:", r["n_ctx_tool_calls"])
    for s in ("ub", "gemma_nr", "gptoss_r", "qwen_r"):
        x = r["sys"][s]
        print(f"     {s:9s} hit={x['hit']} ok={x['ok']} tool={x['tool']} payload={trunc(json.dumps(x['payload'], ensure_ascii=False), 120)}")
