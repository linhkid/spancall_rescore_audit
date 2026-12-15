import sys as _s; _s.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes"); from vlib import *  # noqa
import collections, pickle
tabs = pickle.load(open(OUT + "/tabs.pkl", "rb"))
for sp in ("fair_hermes_eval", "fair_xlam_eval", "full_xlam_eval", "full_hermes_test_ood_schema"):
    samples, raw = load_samples(f"{EVAL}/{sp}.jsonl")
    for b in ("ub",):
        z = [r for r in tabs[sp] if r[b + "_zero"] and r["stratum"] == "F"]
        ct = collections.Counter(); ty = collections.Counter(); ex = {}
        for r in z:
            s = find_tool_schema(samples[r["i"]], r["gold_tool"])
            sig = tuple((p.param_type, p.required, p.enum is not None) for p in s.parameters)
            ct[r["gold_tool"]] += 1; ty[sig if len(sig) <= 2 else f"{len(sig)} params"] += 1
            ex.setdefault(r["gold_tool"], (raw[r["i"]]["utterance"][:130], str(r["gold"])[:120]))
        print(sp, b, "zero-margin F rows", len(z), "distinct tools", len(ct), "\n  schema signature (type, required, enum):", ty.most_common(8), "\n  tools:", ct.most_common(12))
        for k, v in list(ex.items())[:5]: print("     ", k, v)
    # proxy for the collapse guard: repeated string value across >=2 params of the payload that would be newly committed
    for b in PRED:
        P = read_jsonl(PRED[b] % sp)
        for st in ("F", "A"):
            z = [r for r in tabs[sp] if r[b + "_zero"] and r["stratum"] == st]
            def flat(o):
                if isinstance(o, dict): return [x for v in o.values() for x in flat(v)]
                if isinstance(o, list): return [x for v in o for x in flat(v)]
                return [o]
            rep = emp = 0
            for r in z:
                vals = [str(v) for v in flat(P[r["i"]]["payload"]) if v not in (None, True, False, "")]
                rep += len(vals) != len(set(vals)); emp += not P[r["i"]]["payload"] and bool(r["gold"])
            print(f"  {sp} {b} {st}: zero rows {len(z)}; payload repeats a value across params (likely stopped by the collapse guard) {rep}; empty payload although gold has arguments {emp}")
