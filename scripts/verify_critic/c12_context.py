import sys; sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_critic")
from cload import *
import collections
for sp in ("fair_hermes_eval", "full_hermes_eval", "full_hermes_test_ood_schema", "full_hermes_test_ood_para", "fair_xlam_eval", "full_xlam_eval", "full_xlam_test_ood_schema"):
    raw = jl(f"{AUD}/eval_v4/{sp}.jsonl"); F = [r for r in raw if r["stratum"] == "F"]
    keys = collections.Counter(str(x["key"]).split("_")[0] for r in F for x in (r.get("recent_context") or []))
    tr = sum(any("tool_response" in str(x["value"]).lower() for x in (r.get("recent_context") or [])) for r in F)
    tot = np.array([len(r["utterance"]) + sum(len(str(x["key"])) + len(str(x["value"])) for x in (r.get("recent_context") or [])) + len(json.dumps(r["tools"])) for r in raw])
    ctx = np.array([sum(len(str(x["value"])) for x in (r.get("recent_context") or [])) for r in raw]); nt = np.array([len(r.get("recent_context") or []) for r in raw])
    print(f"{sp:30s} rows {len(raw)} context key prefixes {dict(keys)} rows with tool_response text {tr} | all rows: utterance+context+tool JSON chars max {tot.max()} p95 {np.percentile(tot,95):.0f}; context chars max {ctx.max()}; context entries max {nt.max()}; longest single context value {max([len(str(x['value'])) for r in raw for x in (r.get('recent_context') or [])] or [0])}")
H = cached("fair_hermes_eval")
print("== ub - mb on Hermes by row group (committed-only)")
g = {"clean (no context)": [r for r in H if r["clean"]], "leaked": [r for r in H if r["stratum"] == "F" and r["leaked"]]}
for n, S in g.items(): print("  ", n, len(S), "%+.1f [%+.1f, %+.1f]" % boot([r["sys"]["ub"]["ok"] - r["sys"]["mb"]["ok"] for r in S], [r["src"] for r in S]), "share of the lead in rows", sum(r["sys"]["ub"]["ok"] - r["sys"]["mb"]["ok"] for r in S))
