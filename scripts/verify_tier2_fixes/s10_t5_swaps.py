import sys as _s; _s.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes"); from vlib import *  # noqa
import pickle
tabs = pickle.load(open(OUT + "/tabs_f.pkl", "rb"))
def swapped(sid, gold):
    part = sid.split("::swap_", 1)[1].split("::")[0]
    for a in gold:
        if part.startswith(a + "_") and part[len(a) + 1:] in gold:
            b = part[len(a) + 1:]; g = dict(gold); g[a], g[b] = gold[b], gold[a]; return g
for sp in T1:
    samples, raw = load_samples(f"{EVAL}/{sp}.jsonl")
    for b in PRED:
        P = read_jsonl(PRED[b] % sp)
        for r in tabs[sp]:
            if r["stratum"] == "F" and r["kind"] == "swap" and r[b + "_zero"]:
                g2 = swapped(r["sid"], r["gold"]); sc = find_tool_schema(samples[r["i"]], r["gold_tool"]); pay = P[r["i"]]["payload"]
                print(sp, b, r["sid"], "| stored gold right", payload_equal(r["gold"], pay, sc), "| swapped gold right", payload_equal(g2, pay, sc), "| gold", r["gold"], "| payload", pay, "|", raw[r["i"]]["utterance"][:160])
    for b in PRED:
        F = [r for r in tabs[sp] if r["stratum"] == "F"]; A = [r for r in tabs[sp] if r["stratum"] == "A"]
        z = [r for r in F + A if r[b + "_zero"]]
        print(sp, b, "zero-margin commits F+A", len(z), "right", sum(r[b + "_off"] for r in z), "| r7 rows newly committed", sum(r["kind"] == "r7" for r in z), "| A committed before/after", sum(r[b + "_hit"] for r in A), sum(r[b + "_hit"] or r[b + "_zero"] for r in A), "of", len(A))
