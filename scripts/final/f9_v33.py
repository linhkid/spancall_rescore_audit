"""Score the older v3.3 ModernBERT-4K checkpoint (stored in results/v3_3) on the corrected Tier 1 rows, next to both v4 encoders.
Output: out/final/v33_corrected.csv
"""
import csv, json, sys
from pathlib import Path
A = Path("/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit"); sys.path.insert(0, str(A / "scripts"))
OUT = A / "out/final"
import rescore_lib as L
rows = [json.loads(l) for l in open(A / "out/tier1_rows.jsonl", encoding="utf-8")]
cls = {d["row_idx"]: d["structural_class"] for d in map(json.loads, open(OUT / "leak_class_rows.jsonl", encoding="utf-8"))}
out = []
for sp in L.TIER1:
    samples, raws = L.load_split(sp); R = [r for r in rows if r["split"] == sp]
    pred = [L.lean_pred_row(r) for r in L.load_jsonl(L.REPO / "results" / "v3_3" / f"preds_{sp}_twostep.jsonl")]
    assert [str(p["sample_id"]) for p in pred] == [s.sample_id for s in samples], "not row-aligned"
    for s, r, p in zip(samples, R, pred):
        x = L.score_one(s, p); r["v33"] = {"correct": bool(x["correct"]), "ok": bool(x["hit"] and x["correct"]), "hit": bool(x["hit"])}
        rc = raws[r["row_idx"]]["recent_context"]; prose = sum(1 for c in rc if str(c["key"]).startswith("reply_") and "<tool_call>" not in str(c["value"]))
        c = cls.get(r["row_idx"]) if r["corpus"] == "hermes" else None
        r["valid"] = r["stratum"] == "F" and r["kind"] != "swap" and (not r["ctx_has_gold_call"] or (c == "gold answers the last turn" and not prose < r["n_prev_user_turns"]))
    F = [r for r in R if r["stratum"] == "F"]
    sets = [("all extractable rows, paper metric", F, "correct"), ("all extractable rows, committed only", F, "ok"), ("rows whose gold is valid, committed only", [r for r in F if r["valid"]], "ok"),
            ("gold invalid for the last turn, committed only", [r for r in F if not r["valid"] and r["kind"] != "swap"], "ok"), ("swap rows, benchmark gold, committed only", [r for r in F if r["kind"] == "swap"], "ok")]
    for n, S, k in sets:
        if S: out.append({"corpus": R[0]["corpus"], "rows": n, "n": len(S), "v3.3 ModernBERT-4K": round(100*sum(r["v33"][k] for r in S)/len(S), 1), "v4 ModernBERT-8K": round(100*sum(r["sys"]["mb"][k] for r in S)/len(S), 1), "v4 UltraBERT-32K": round(100*sum(r["sys"]["ub"][k] for r in S)/len(S), 1)})
with open(OUT / "v33_corrected.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
for x in out: print(x)
