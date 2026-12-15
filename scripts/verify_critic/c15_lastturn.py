import sys; sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_critic")
from cload import *; from cload import _deep_equal
import re
H = [r for r in cached("fair_hermes_eval") if r["stratum"] == "F"]
samples, _ = load_samples(f"{AUD}/eval_v4/fair_hermes_eval.jsonl")
def last_calls(r):
    idx = max(int(str(x["key"]).split("_")[1]) for x in r["ctx"] if str(x["key"]).startswith("reply_")); return [(n, a) for k, n, a in r["calls"] if k == f"reply_{idx}"]
def thanks(r): return bool(re.search(r"\bthank", r["utt"], re.I)) and len(r["utt"].split()) < 30 and "?" not in r["utt"]
def need(r):
    """what the last user turn calls for: ('none',) or ('call', [acceptable (tool, args)])"""
    if not r["leaked"]: return "call", "gold"
    lc = last_calls(r)
    if not lc or (thanks(r) and r["kind"] != "swap"): return "none", None
    if any(n == r["gt"] and _deep_equal(a, r["ga"]) for n, a in lc): return "call", "gold"
    return "call", lc
def right(r, k, swap):
    s = r["sys"][k]; kd, what = need(r)
    if kd == "none": return float(not s["hit"])
    if what == "gold":
        if r["kind"] == "swap":
            a, b = bool(s["ok"]), bool(s.get("ok_s")); return float({"exchanged": b, "stored": a, "either": a or b}[swap])
        return float(s["ok"])
    return float(s["hit"] and any(s["tool"] == n and payload_equal(a, s["pay"], find_tool_schema(samples[r["i"]], n)) for n, a in what))
import collections
print(collections.Counter((need(r)[0], need(r)[1] if isinstance(need(r)[1], str) or need(r)[1] is None else "other call", r["kind"] == "swap", r["leaked"]) for r in H))
for swap in ("exchanged", "stored", "either"):
    print("swap rows scored against", swap, "| all 1277:", {k: round(100*np.mean([right(r, k, swap) for r in H]), 1) for k in list(SC)+LL})
    L = [r for r in H if r["leaked"]]; print("      leaked 944:", {k: round(100*np.mean([right(r, k, swap) for r in L]), 1) for k in list(SC)+LL})
N = [r for r in H if r["kind"] != "swap"]; print("without the 148 swap rows, n", len(N), {k: round(100*np.mean([right(r, k, "stored") for r in N]), 1) for k in list(SC)+LL})
print("== naive structural rule: thank-yous that follow the gold call still count as needing the gold call")
_t = thanks
def thanks(r): return False
for swap in ("exchanged",): print("   all 1277:", {k: round(100*np.mean([right(r, k, swap) for r in H]), 1) for k in list(SC)+LL})
