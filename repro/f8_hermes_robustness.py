"""Does the Hermes conclusion depend on which rows are excluded? Score F rows against three alternative 'valid' row sets and a corrected target.
Output: out/final/hermes_robustness.csv
"""
import csv, json, re
from collections import Counter
from pathlib import Path
import sys
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parent))
from rescore_paths import AUDIT as A
_ = A; OUT = A / "out/final"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent)); import rescore_lib as L
SYS = ["ub", "mb", "gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]
rows = [json.loads(l) for l in open(A / "out/tier1_rows.jsonl", encoding="utf-8")]
cls = {d["row_idx"]: d for d in map(json.loads, open(OUT / "leak_class_rows.jsonl", encoding="utf-8"))}
H = [r for r in rows if r["corpus"] == "hermes" and r["stratum"] == "F"]
for r in H: r["cls"] = cls.get(r["row_idx"], {}).get("structural_class", "no context"); r["next"] = cls.get(r["row_idx"], {}).get("original_next_calls")
# A conversation that ended on the user's turn: every earlier user turn has one prose reply, and the loader drops the final assistant
# turn, so fewer prose replies than earlier user turns means the last user message was never answered (all such rows are thank-yous).
raw_h = [json.loads(l) for l in open(A / "eval_v4/fair_hermes_eval.jsonl", encoding="utf-8")]
def ended_on_user(r):
    rc = raw_h[r["row_idx"]]["recent_context"]; prose = sum(1 for x in rc if str(x["key"]).startswith("reply_") and "<tool_call>" not in str(x["value"]))
    return prose < r["n_prev_user_turns"]
c3 = [r for r in H if r["cls"] == "gold answers the last turn"]
print("class 'gold answers the last turn':", len(c3), "| swap rows among them:", sum(r["kind"] == "swap" for r in c3), "| conversation ended on the user's turn:", sum(ended_on_user(r) for r in c3))
for r in [r for r in c3 if ended_on_user(r)][:6]: print("     e.g.", r["utterance"][:90].replace("\n", " "), "| gold", r["gold_tool"])
print("kinds by class:", {k: dict(Counter(r["kind"] for r in H if r["cls"] == k)) for k in sorted({r["cls"] for r in H})})
def ok(r, s): return r["sys"][s]["ok"]
def target_ok(r, s):
    p = r["sys"][s]
    if r["cls"] == "last turn got no tool call" or (r["cls"] != "no context" and ended_on_user(r)): return not p["hit"]   # the last message needs no call
    if r["kind"] == "swap" and r["cls"] != "last turn needs a different call" and r["cls"] != "last turn got no tool call": return p.get("ok_swapfix", False)
    if r["cls"] == "last turn needs a different call": return bool(p["hit"] and any(p["tool"] == a[0] and L._deep_equal(a[1], p["payload"]) for a in r["next"]))
    return p["ok"]
SETS = [("clean rows (no context, no swap)", [r for r in H if r["cls"] == "no context" and r["kind"] != "swap"], ok),
        ("gold answers last turn, no swap, conversation did not end on that turn", [r for r in c3 if r["kind"] != "swap" and not ended_on_user(r)], ok),
        ("both of the above (every row whose gold is valid)", [r for r in H if r["kind"] != "swap" and (r["cls"] == "no context" or (r["cls"] == "gold answers the last turn" and not ended_on_user(r)))], ok),
        ("all F rows, scored against what the last turn needs", H, target_ok),
        ("all F rows, benchmark gold (paper)", H, ok)]
out = []
for n, R, f in SETS:
    d = {"row set": n, "n": len(R), **{s: round(100*sum(f(r, s) for r in R)/len(R), 1) for s in SYS}}; out.append(d); print(d)
for cx in ("normal", "complex"):
    R = [r for r in SETS[2][1] if r["complexity"] == cx]; d = {"row set": f"every valid-gold row, {cx}", "n": len(R), **{s: round(100*sum(ok(r, s) for r in R)/len(R), 1) for s in SYS}}; out.append(d); print(d)
with open(OUT / "hermes_robustness.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
