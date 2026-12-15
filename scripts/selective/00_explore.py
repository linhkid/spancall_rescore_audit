"""Exploration only: inspect field types / distributions in tier1_rows.jsonl. Prints, writes nothing."""
import json, sys
from collections import Counter
ROWS = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/out/tier1_rows.jsonl"
rows = [json.loads(l) for l in open(ROWS)]
print("rows", len(rows))
r0 = rows[0]
print({k: (type(v).__name__) for k, v in r0.items()})
for name in ("ub", "gemma_nr"):
    print(name, {k: (type(v).__name__, (v if not isinstance(v, (dict, list)) else "...")) for k, v in r0["sys"][name].items()})
for corpus in ("hermes", "xlam"):
    R = [r for r in rows if r["corpus"] == corpus]
    for k in ("ub", "mb"):
        c = Counter()
        for r in R:
            s = r["sys"][k]
            c[("hit", s["hit"], "status", s["status"], "reason", (str(s["reason"]).split(":")[0] if s["reason"] else None), "conf_none", s["conf"] is None, "margin_none", s["margin"] is None, "tool_none", s["tool"] is None, "payload_none", s["payload"] is None)] += 1
        print(corpus, k)
        for kk, v in sorted(c.items(), key=lambda x: -x[1]):
            print("   ", v, kk)
        confs = [r["sys"][k]["conf"] for r in R if r["sys"][k]["conf"] is not None]
        margs = [r["sys"][k]["margin"] for r in R if r["sys"][k]["margin"] is not None]
        import statistics as st
        def q(v):
            v = sorted(v); n = len(v)
            return [round(v[int(p * (n - 1))], 4) for p in (0, .05, .25, .5, .75, .95, 1)]
        print("    conf quantiles", q(confs), "n", len(confs), "unique", len(set(confs)))
        print("    margin quantiles", q(margs), "n", len(margs), "unique", len(set(margs)))
        ch = [r["sys"][k]["conf"] for r in R if r["sys"][k]["hit"]]
        cn = [r["sys"][k]["conf"] for r in R if not r["sys"][k]["hit"] and r["sys"][k]["conf"] is not None]
        print("    conf | hit", q(ch) if ch else None, " conf | not hit", q(cn) if cn else None)
        mh = [r["sys"][k]["margin"] for r in R if r["sys"][k]["hit"] and r["sys"][k]["margin"] is not None]
        mn = [r["sys"][k]["margin"] for r in R if not r["sys"][k]["hit"] and r["sys"][k]["margin"] is not None]
        print("    margin | hit", q(mh) if mh else None, " margin | not hit", q(mn) if mn else None)
    # LLM tokens
    for k in ("gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"):
        ti = [r["sys"][k]["tok_in"] for r in R]; to = [r["sys"][k]["tok_out"] for r in R]
        print(corpus, k, "tok_in None", sum(1 for x in ti if x is None), "tok_out None", sum(1 for x in to if x is None),
              "mean in", round(sum(x or 0 for x in ti) / len(R), 2), "mean out", round(sum(x or 0 for x in to) / len(R), 2),
              "errors", sum(1 for r in R if r["sys"][k]["llm_error"]), "zero-token rows", sum(1 for a, b in zip(ti, to) if not a and not b))
    print(corpus, "kind x stratum", Counter((r["stratum"], r["kind"]) for r in R))
    print(corpus, "A rows leaked", Counter((r["kind"], r["ctx_has_gold_call"], r["n_recent"] > 0) for r in R if r["stratum"] == "A"))
    print(corpus, "F rows leaked", Counter((r["kind"], r["ctx_has_gold_call"], r["n_recent"] > 0) for r in R if r["stratum"] == "F"))
    print(corpus, "A rows gold_tool None", sum(1 for r in R if r["stratum"] == "A" and r["gold_tool"] is None))
    print(corpus, "dup", Counter((r["stratum"], r["dup_id"], r["first_of_id"]) for r in R))
    print(corpus, "cohort", Counter((r["stratum"], r["cohort"], r["kind"]) for r in R))
    print(corpus, "roots", len(set(r["root"] for r in R)), "roots in F", len(set(r["root"] for r in R if r["stratum"] == "F")))
