"""Exploration 2: look at zero-margin low_joint_margin rows (F1 candidates)."""
import json, sys
from collections import Counter
sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts")
import rescore_lib as L

rows = [json.loads(l) for l in open(L.OUT / "tier1_rows.jsonl", encoding="utf-8")]
by_split = {}
for r in rows:
    by_split.setdefault(r["split"], []).append(r)
for split in L.TIER1:
    samples, raws = L.load_split(split)
    R = by_split[split]
    assert len(R) == len(samples)
    for k in ("ub", "mb"):
        preds = L.sc_pred_rows(k, split)
        c = Counter()
        shown = 0
        for i, (s, raw, r, p) in enumerate(zip(samples, raws, R, preds)):
            assert r["sample_id"] == s.sample_id == str(p["sample_id"])
            sr = r["sys"][k]
            if sr["hit"] or not str(sr["reason"]).startswith("low_joint_margin"):
                continue
            if p["joint_margin"] != 0:
                continue
            sch = L.find_tool_schema(s, p.get("tool_name"))
            npar = len(sch.parameters) if sch is not None else None
            nreq = sum(1 for q in sch.parameters if q.required) if sch is not None else None
            pay = p.get("payload")
            part = p.get("payload_partial")
            key = (r["stratum"], "npar=%s" % (npar if npar is not None and npar < 3 else "3+"), "paylen=%s" % (len(pay) if isinstance(pay, dict) else None), "correct=%s" % sr["correct"])
            c[key] += 1
            c[(r["stratum"], "pay==partial", pay == part)] += 1
            c[(r["stratum"], "reason", sr["reason"])] += 1
            c[(r["stratum"], "kind", r["kind"])] += 1
            c[(r["stratum"], "toolmatch", p.get("tool_name") == r["gold_tool"])] += 1
            if shown < 12 and npar and npar > 0:
                shown += 1
                print("   EX", split, k, r["stratum"], r["kind"], "| tool", p.get("tool_name"), "gold_tool", r["gold_tool"], "| npar", npar, "nreq", nreq,
                      "| payload", json.dumps(pay, ensure_ascii=False)[:200], "| gold", json.dumps(r["gold_args"], ensure_ascii=False)[:200], "| correct", sr["correct"],
                      "| utt", r["utterance"][:120].replace("\n", " "))
        print(split, k)
        for kk, v in sorted(c.items(), key=str):
            print("    ", kk, v)
