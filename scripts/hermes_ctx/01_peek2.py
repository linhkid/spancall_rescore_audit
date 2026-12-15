"""Exploration only: structure of leaked rows (swap/case/shuffle variants), stratum A context rows,
LLM prediction rows. Prints truncated strings; nothing from the data is executed.
Usage: <python> -I -B 01_peek2.py
"""
import json
from collections import Counter, defaultdict

AUDIT = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit"
REPO = "/Users/linhnguyen/Documents/Work/Research/spancall_all/spancall"


def trunc(s, n=300):
    s = str(s).replace("\n", "\\n")
    return s if len(s) <= n else s[:n] + f"...[+{len(s)-n}]"


rows = [json.loads(l) for l in open(f"{AUDIT}/eval_v4/fair_hermes_eval.jsonl", encoding="utf-8")]
t1 = [json.loads(l) for l in open(f"{AUDIT}/out/tier1_rows.jsonl", encoding="utf-8") if '"corpus": "hermes"' in l]
assert len(rows) == len(t1) == 1735
assert all(a["sample_id"] == b["sample_id"] for a, b in zip(rows, t1))

# --- id families
by_root = defaultdict(list)
for i, r in enumerate(t1):
    by_root[r["root"]].append(i)
leak_roots = {r["root"] for r in t1 if r["stratum"] == "F" and r["ctx_has_gold_call"]}
print("leaked F rows:", sum(1 for r in t1 if r["stratum"] == "F" and r["ctx_has_gold_call"]), "distinct roots:", len(leak_roots))
print("rows per root among leaked F:", Counter(sum(1 for i in v if t1[i]["stratum"] == "F" and t1[i]["ctx_has_gold_call"]) for k, v in by_root.items() if k in leak_roots))
print("sample ids (first 12 leaked):")
n = 0
for r in t1:
    if r["stratum"] == "F" and r["ctx_has_gold_call"]:
        print("   ", r["row_idx"], r["kind"], r["sample_id"], r["aug_chain"])
        n += 1
        if n >= 12:
            break

# --- a leaked swap row and its base
print("\n=== leaked swap examples")
n = 0
for i, r in enumerate(t1):
    if r["stratum"] == "F" and r["ctx_has_gold_call"] and r["kind"] == "swap":
        raw = rows[i]
        print("\n--- swap row", r["row_idx"], r["sample_id"], "pair", r["swap_pair"])
        print("utt:", trunc(raw["utterance"], 400))
        print("gold:", trunc(json.dumps(raw["ground_truth_calls"][0]), 400))
        for c in raw["recent_context"]:
            print("   ", c["key"], "|", trunc(c["value"], 300))
        print("metadata:", trunc(json.dumps({k: v for k, v in raw["metadata"].items() if k not in ("h4_reasons",)}), 700))
        # base row with same root and natural kind
        for j in by_root[r["root"]]:
            if t1[j]["kind"] == "natural":
                rb = rows[j]
                print("  BASE", t1[j]["row_idx"], t1[j]["sample_id"], t1[j]["stratum"])
                print("  base utt:", trunc(rb["utterance"], 400))
                for c in rb["recent_context"]:
                    print("      ", c["key"], "|", trunc(c["value"], 300))
        n += 1
        if n >= 3:
            break

print("\n=== leaked case examples")
n = 0
for i, r in enumerate(t1):
    if r["stratum"] == "F" and r["ctx_has_gold_call"] and r["kind"] == "case":
        raw = rows[i]
        print("\n--- case row", r["row_idx"], r["sample_id"])
        print("utt:", trunc(raw["utterance"], 400))
        print("gold:", trunc(json.dumps(raw["ground_truth_calls"][0]), 400))
        for c in raw["recent_context"]:
            print("   ", c["key"], "|", trunc(c["value"], 300))
        print("metadata:", trunc(json.dumps({k: v for k, v in raw["metadata"].items() if k not in ("h4_reasons",)}), 700))
        n += 1
        if n >= 2:
            break

# --- stratum A rows with context
print("\n=== stratum A with context")
A = [(i, r) for i, r in enumerate(t1) if r["stratum"] == "A"]
print("A rows:", len(A), "with ctx:", sum(1 for i, r in A if r["n_recent"] > 0), "ctx_has_gold_call:", sum(1 for i, r in A if r["ctx_has_gold_call"]))
print("A: config x kind x has_ctx x leaked:", Counter((r["config"], r["kind"], r["n_recent"] > 0, r["ctx_has_gold_call"]) for i, r in A))
print("A: cohort:", Counter((r["cohort"], r["n_recent"] > 0, r["ctx_has_gold_call"]) for i, r in A))
print("A: abstain_reason:", Counter(str(rows[i]["metadata"].get("abstain_reason")) for i, r in A))
n = 0
for i, r in A:
    if r["n_recent"] > 0 and r["kind"] != "r7":
        raw = rows[i]
        print("\n--- A row", r["row_idx"], r["sample_id"], r["kind"], r["cohort"])
        print("utt:", trunc(raw["utterance"], 300))
        print("gold:", trunc(json.dumps(raw["ground_truth_calls"][0]), 300))
        for c in raw["recent_context"]:
            print("   ", c["key"], c.get("source"), "|", trunc(c["value"], 250))
        print("metadata:", trunc(json.dumps({k: v for k, v in raw["metadata"].items()}), 600))
        n += 1
        if n >= 3:
            break
n = 0
for i, r in A:
    if r["kind"] == "r7":
        raw = rows[i]
        print("\n--- A r7 row", r["row_idx"], r["sample_id"], r["kind"], r["cohort"])
        print("utt:", trunc(raw["utterance"], 300))
        print("gold:", trunc(json.dumps(raw["ground_truth_calls"][0]), 300))
        for c in raw["recent_context"]:
            print("   ", c["key"], c.get("source"), "|", trunc(c["value"], 250))
        print("metadata:", trunc(json.dumps({k: v for k, v in raw["metadata"].items()}), 600))
        n += 1
        if n >= 2:
            break

# --- LLM pred row structure
print("\n=== LLM pred rows")
p = f"{REPO}/results/v4_eval/llm/google-gemma-4-26b-a4b-it-noreasoning/fair_hermes_eval_preds.jsonl"
L = [json.loads(l) for l in open(p, encoding="utf-8")]
print("n", len(L), "keys", sorted(L[0].keys()))
print(trunc(json.dumps(L[0]), 700))
print("status", Counter(r.get("status") for r in L), "abstain_reason", Counter(str(r.get("abstain_reason"))[:40] for r in L).most_common(6))
print("n calls", Counter(len(r.get("calls") or []) for r in L))
p = f"{REPO}/results/v4_eval/spancall_v4_ultrabert_32k/preds_fair_hermes_eval_twostep.jsonl"
S = [json.loads(l) for l in open(p, encoding="utf-8")]
print("SC n", len(S), "keys", sorted(S[0].keys()))
print(trunc(json.dumps(S[0]), 1500))
print("status", Counter(r.get("status") for r in S), "abstain_reason", Counter(str(r.get("abstain_reason"))[:60] for r in S).most_common(12))
