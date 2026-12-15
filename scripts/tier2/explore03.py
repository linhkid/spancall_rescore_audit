"""Exploration 3: composition + first look at corrected rates (scratch; final tables come from analyze_*.py)."""
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2lib as T

rows = T.load_rows()
by = {}
for r in rows: by.setdefault(r["split"], []).append(r)
for sp in T.SPLITS:
    R = by[sp]; F = [r for r in R if T.is_F(r)]
    print("=" * 110)
    print(sp, "rows", len(R), "F", len(F), "A", len(R) - len(F))
    print("  kinds all:", dict(Counter(r["kind"] for r in R)))
    print("  kinds F  :", dict(Counter(r["kind"] for r in F)))
    print("  cohort   :", dict(Counter(r["cohort"] for r in R)))
    print("  complexity F:", dict(Counter(r["complexity"] for r in F)))
    print("  leaked F:", sum(1 for r in F if T.leaked(r)), " ctx_has_gold_call(any corpus) F:", sum(1 for r in F if r["ctx_has_gold_call"]),
          " F with any context:", sum(1 for r in F if r["n_recent"] > 0), " F with reply rows:", sum(1 for r in F if r["n_reply_rows"] > 0),
          " F ctx same tool:", sum(1 for r in F if r["ctx_has_same_tool_call"]))
    print("  leaked by kind (F):", dict(Counter(r["kind"] for r in F if T.leaked(r))))
    print("  roots all:", len({r["root"] for r in R}), " roots F:", len({r["root"] for r in F}),
          " dup-id rows:", sum(1 for r in R if r["dup_id"]), " extra rows (rows-unique ids):", len(R) - len({r["sample_id"] for r in R}),
          " dup-id rows F:", sum(1 for r in F if r["dup_id"]))
    print("  clean F:", sum(1 for r in F if T.clean(r)), " clean natural:", sum(1 for r in F if T.clean_natural(r)),
          " clean natural scalar:", sum(1 for r in F if T.clean_natural_scalar(r)))
    print("  config F:", dict(Counter(r["config"] for r in F)))
    for k in T.SC:
        print(f"  [{k}] official(by-id)={T.pct(T.rate(F,k,'off_correct'),2)} hit_F(by-id)={T.pct(T.rate(F,k,'off_hit'),2)} | row-aligned official={T.pct(T.rate(F,k,'correct'),2)} hit={T.pct(T.rate(F,k,'hit'),2)} "
              f"| committed-only={T.pct(T.rate(F,k,'ok'),2)} strict={T.pct(T.rate(F,k,'ok_strict'),2)} "
              f"| clean={T.pct(T.rate([r for r in F if T.clean(r)],k,'ok'),2)} clean-nat={T.pct(T.rate([r for r in F if T.clean_natural(r)],k,'ok'),2)} "
              f"clean-nat-scalar={T.pct(T.rate([r for r in F if T.clean_natural_scalar(r)],k,'ok'),2)}")
        print(f"       rows where by-id pred differs: {sum(1 for r in R if r['sys'][k]['off_pred_differs'])}  F rows with off_correct != correct: {sum(1 for r in F if r['sys'][k]['off_correct'] != r['sys'][k]['correct'])}"
              f"  F rows with off_hit != hit: {sum(1 for r in F if r['sys'][k]['off_hit'] != r['sys'][k]['hit'])}")
        for kd in ("natural", "shuffle", "case", "swap"):
            sub = [r for r in F if r["kind"] == kd]
            subl = [r for r in sub if T.leaked(r)]; subn = [r for r in sub if not T.leaked(r)]
            print(f"       kind={kd:8s} n={len(sub):5d} ok={T.pct(T.rate(sub,k,'ok'))} | leaked n={len(subl)} ok={T.pct(T.rate(subl,k,'ok'))} | non-leaked n={len(subn)} ok={T.pct(T.rate(subn,k,'ok'))}")
