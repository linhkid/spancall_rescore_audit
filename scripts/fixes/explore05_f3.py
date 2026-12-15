"""Exploration 5: missing_required abstentions (F3 candidates)."""
import json, sys, re
from collections import Counter
sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts")
import rescore_lib as L

rows = [json.loads(l) for l in open(L.OUT / "tier1_rows.jsonl", encoding="utf-8")]
by_split = {}
for r in rows:
    by_split.setdefault(r["split"], []).append(r)

def get_path(d, path):
    """Look up a (possibly dotted) leaf path in a nested gold dict. Returns (found, value)."""
    if isinstance(d, dict) and path in d:
        return True, d[path]
    parts = path.split(".")
    # try all splits because keys may contain dots/spaces
    for i in range(1, len(parts)):
        head = ".".join(parts[:i]); tail = ".".join(parts[i:])
        if isinstance(d, dict) and head in d:
            ok, v = get_path(d[head], tail)
            if ok:
                return True, v
    return False, None

for split in L.TIER1:
    samples, raws = L.load_split(split)
    R = by_split[split]
    for k in ("ub", "mb"):
        preds = L.sc_pred_rows(k, split)
        c = Counter(); shown = 0
        for i, (s, raw, r, p) in enumerate(zip(samples, raws, R, preds)):
            reason = str(p.get("abstain_reason"))
            if p["hit"] or not reason.startswith("schema_invalid: missing_required:"):
                continue
            names_reason = reason.split("missing_required:", 1)[1]
            mr = (p.get("calls") or [{}])[0].get("missing_required") or []
            c[(r["stratum"], "reason_matches_calls_mr", ",".join(mr) == names_reason)] += 1
            c[(r["stratum"], "n_missing", min(len(mr), 3))] += 1
            c[(r["stratum"], "tool_match", p.get("tool_name") == r["gold_tool"])] += 1
            sch = L.find_tool_schema(s, p.get("tool_name"))
            gold = r["gold_args"]
            vals = []
            for m in mr:
                ok, v = get_path(gold, m)
                ps = next((q for q in sch.parameters if q.name == m), None)
                vals.append((m, ok, v, ps.param_type if ps else None))
            allnum = all(ok and isinstance(v, (int, float)) and not isinstance(v, bool) for (_, ok, v, _) in vals) and len(vals) > 0
            big = allnum and all(v >= 1000 for (_, _, v, _) in vals)
            c[(r["stratum"], "all_missing_numeric", allnum, "all>=1000", big)] += 1
            if allnum:
                for (_, _, v, t) in vals:
                    c[(r["stratum"], "missing numeric declared type", t, ">=1000" if v >= 1000 else "<1000")] += 1
            if shown < 10 and r["stratum"] == "F":
                shown += 1
                print("  EX", split, k, r["kind"], "| missing", vals, "| partial", json.dumps(p.get("payload_partial"), ensure_ascii=False)[:150],
                      "| gold", json.dumps(gold, ensure_ascii=False)[:150], "| utt", r["utterance"][:150].replace("\n", " "))
        print(split, k)
        for kk, v in sorted(c.items(), key=str):
            print("    ", kk, v)
