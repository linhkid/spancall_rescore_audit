"""(1) Re-implement the paper's 'swap' counter, check it against the stored funnel, then split it into swap rows vs all other rows.
(2) Classify all leaked Hermes F rows from the conversation's own structure.
    Context = every user turn but the last (turn_i) and every assistant turn but the last (reply_i). So:
      - last kept assistant turn is a <tool_call>  -> that call is the original assistant's answer to the LAST user turn
            same as gold -> 'gold answers the last turn (and is written in the context)'
            different    -> 'last turn needs a DIFFERENT call than the gold'
      - otherwise the original assistant answered the last user turn in prose -> 'last turn got no tool call'
      - the conversation stops on the user's last message ("thank you") -> 'last turn got no tool call' as well
Outputs: out/final/swap_counter.csv, leak_classes.csv, leak_class_rows.jsonl
"""
import csv, json, re, sys
from collections import Counter
from pathlib import Path
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parent))
from rescore_paths import AUDIT as A
_ = A; OUT = A / "out/final"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rescore_lib as L, build_rows as BR
SC = ["ub", "mb"]; LLMS = ["gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]; SYS = SC + LLMS
rows = [json.loads(l) for l in open(A / "out/tier1_rows.jsonl", encoding="utf-8")]
raws = {sp: [json.loads(l) for l in open(A / f"eval_v4/{sp}.jsonl", encoding="utf-8")] for sp in L.TIER1}
name = {"ub": L.SC_MODELS["ub"], "mb": L.SC_MODELS["mb"], **{v: f"llm:{k}" for k, v in L.LLM_SHORT.items()}}
stored = {(r["split"], r["system"]): r for r in json.load(open(L.RESULTS / "paper_funnel.json"))}
# SpanCall by-id mapping (last wins), as the paper's notebook did
sc_by = {(k, sp): L.sc_preds_by_id(k, sp) for k in SC for sp in L.TIER1}
ll_by = {(L.LLM_SHORT[s], sp): L.llm_preds_by_id(s, sp) for s in L.LLM_SLUGS for sp in L.TIER1}
def is_swap(g, p):
    gv = [str(v).lower() for v in g.values()]; pv = [str(v).lower() for v in p.values()]
    return sorted(gv) == sorted(pv) and gv != pv
out = []; worst = 0
for sp in L.TIER1:
    for s in SYS:
        c = Counter()
        for r in rows:
            if r["split"] != sp or r["stratum"] != "F": continue
            p = (sc_by[(s, sp)] if s in SC else ll_by[(s, sp)]).get(r["sample_id"]) or {}
            if not p.get("hit") or p.get("tool_name") != r["gold_tool"]: continue
            pay = p.get("payload") or {}; g = r["gold_args"]
            if set(pay) != set(g): continue
            ok = L.payload_equal(g, pay, None) if False else None
            rec = r["sys"][s]; correct = rec.get("off_correct", rec["correct"])
            if not correct and is_swap(g, pay): c["swap rows" if r["kind"] == "swap" else "other rows"] += 1
        tot = sum(c.values()); st = stored[(sp, name[s])]["swap"]; worst = max(worst, abs(tot - st))
        out.append({"split": sp, "system": s, "stored_count": st, "recomputed": tot, "on_swap_rows": c["swap rows"], "on_all_other_rows": c["other rows"]})
with open(OUT / "swap_counter.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print("paper's swap counter: max |recomputed - stored| =", worst)
for x in out: print("  ", x)
tot = Counter()
for x in out:
    if x["system"] in LLMS: tot[(x["split"], "on")] += x["on_swap_rows"]; tot[(x["split"], "off")] += x["on_all_other_rows"]
for sp in L.TIER1: print(f"  LLM swaps in {sp}: {tot[(sp,'on')]} on swap rows, {tot[(sp,'off')]} on all other rows ({100*tot[(sp,'on')]/(tot[(sp,'on')]+tot[(sp,'off')]):.1f}% on swap rows)")

# ---------------------------------------------------------------- leak classes
def idx(k): return int(re.search(r"(\d+)$", k).group(1))
def ended_on_user(r, rc):
    """The conversation stops on the user's message: the loader drops the final assistant turn, so there are fewer prose replies than earlier user turns."""
    return sum(1 for x in rc if str(x["key"]).startswith("reply_") and "<tool_call>" not in str(x["value"])) < r["n_prev_user_turns"]
lr = []; weird = Counter()
for r in rows:
    if r["corpus"] != "hermes" or r["stratum"] != "F" or not r["ctx_has_gold_call"]: continue
    rc = raws[r["split"]][r["row_idx"]]["recent_context"]
    rep = sorted([x for x in rc if str(x["key"]).startswith("reply_")], key=lambda x: idx(x["key"])); last = rep[-1]
    calls = BR.parse_ctx_calls(str(last["value"]))
    if "<tool_call>" in str(last["value"]) and not calls: weird["unparsed"] += 1
    if ended_on_user(r, rc): calls = []   # the last printed call answered an earlier message; the final "thank you" got none
    eq = lambda a: a[0] == r["gold_tool"] and L._deep_equal(a[1], r["gold_args"])
    if calls: cls = "gold answers the last turn" if any(eq(a) for a in calls) else "last turn needs a different call"
    else: cls = "last turn got no tool call"
    lr.append((r, cls, calls))
print("\nleaked Hermes F rows:", len(lr), "| unparsed last calls:", dict(weird))
tab = []
for cls in ("last turn got no tool call", "last turn needs a different call", "gold answers the last turn"):
    R = [(r, c) for r, k, c in lr if k == cls]; n = len(R)
    for s in SYS:
        hit = sum(r["sys"][s]["hit"] for r, _ in R); ok = sum(r["sys"][s]["ok"] for r, _ in R)
        true_ok = sum(1 for r, c in R if c and r["sys"][s]["hit"] and any(r["sys"][s]["tool"] == a[0] and L._deep_equal(a[1], r["sys"][s]["payload"]) for a in c))
        tab.append({"class": cls, "n": n, "share_pct": round(100*n/len(lr), 1), "system": s, "commit_pct": round(100*hit/n, 1), "scored_right_pct": round(100*ok/n, 1),
                    "matches_original_assistant_call_pct": round(100*true_ok/n, 1) if cls != "last turn got no tool call" else "", "no_call_pct": round(100*(n-hit)/n, 1)})
with open(OUT / "leak_classes.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(tab[0].keys())); w.writeheader(); w.writerows(tab)
for cls in dict.fromkeys(x["class"] for x in tab):
    rs = [x for x in tab if x["class"] == cls]; print(f"\n[{cls}] n={rs[0]['n']} ({rs[0]['share_pct']}%)")
    print("   commit %            : " + "  ".join(f"{x['system']}:{x['commit_pct']}" for x in rs))
    print("   scored right %      : " + "  ".join(f"{x['system']}:{x['scored_right_pct']}" for x in rs))
    if rs[0]["matches_original_assistant_call_pct"] != "": print("   = original next call: " + "  ".join(f"{x['system']}:{x['matches_original_assistant_call_pct']}" for x in rs))
with open(OUT / "leak_class_rows.jsonl", "w", encoding="utf-8") as fh:
    for r, k, c in lr: fh.write(json.dumps({"row_idx": r["row_idx"], "sample_id": r["sample_id"], "kind": r["kind"], "structural_class": k, "utterance": r["utterance"], "gold": [r["gold_tool"], r["gold_args"]], "original_next_calls": c}, ensure_ascii=False) + "\n")
import random
rnd = random.Random(3)
for cls in ("last turn got no tool call", "last turn needs a different call", "gold answers the last turn"):
    print("\nexamples:", cls)
    for r, k, c in rnd.sample([x for x in lr if x[1] == cls], 5): print("   -", r["utterance"][:130].replace("\n", " "), "| gold", r["gold_tool"], json.dumps(r["gold_args"])[:90], "| next", json.dumps(c)[:110])
# how do SpanCall's answers on leaked rows relate to the leaked text
