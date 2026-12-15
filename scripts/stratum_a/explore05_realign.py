"""Exploration 5: does the repository's ReverseAligner (settings from scripts/prepare_data.py) reproduce the
stored stratum / h4_reasons of the non-r7 rows in the raw eval splits?  If yes, it can be used to say which
stratum the de-injected base of an r7 row would get.  Deterministic string matching only; no model is run.
Read-only; prints to stdout.
"""
import json
import sys
from collections import Counter

sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts")
import rescore_lib as L  # noqa: E402  (puts the repository on sys.path)

from spancall.data.align import ReverseAligner  # noqa: E402
from spancall.data.schema import UnifiedSample  # noqa: E402

AUDIT = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit"
ALIGNER = ReverseAligner(fuzzy_matching=False, max_date_drift_days=14, align_json_mode_keys=True)


def load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def realign(row):
    d = dict(row)
    d["metadata"] = dict(row.get("metadata") or {})
    s = UnifiedSample.from_dict(d)
    out = ALIGNER.align(s)
    return str(out.stratum.value), dict(out.metadata.get("h4_reasons") or {}), out.metadata.get("abstain_reason")


for corpus in ("hermes", "xlam"):
    for src in (f"{AUDIT}/eval_v4/fair_{corpus}_eval.jsonl", f"{AUDIT}/raw_jsonl/{corpus}_eval.jsonl"):
        rows = load(src)
        agree = Counter()
        h4_agree = Counter()
        errs = Counter()
        examples = []
        for r in rows:
            md = r.get("metadata") or {}
            aug = str(md.get("aug_type"))
            try:
                st, h4, ar = realign(r)
            except Exception as exc:  # noqa: BLE001
                errs[type(exc).__name__] += 1
                continue
            agree[(aug, r.get("stratum"), st)] += 1
            if aug != "adversarial_r7":
                same_h4 = (h4 == (md.get("h4_reasons") or {}))
                h4_agree[(aug, same_h4)] += 1
                if (st != r.get("stratum") or not same_h4) and len(examples) < 3:
                    examples.append((r["sample_id"], r.get("stratum"), st, md.get("h4_reasons"), h4))
        print("=" * 100)
        print(src.split("/")[-2] + "/" + src.split("/")[-1], "rows", len(rows), "errors", dict(errs))
        print(" (aug_type, stored stratum, re-aligned stratum):")
        for k, v in sorted(agree.items()):
            print("    ", k, v)
        print(" h4_reasons identical (non-r7):", sorted(h4_agree.items()))
        for e in examples:
            print("   MISMATCH", json.dumps(e, ensure_ascii=False)[:600])
