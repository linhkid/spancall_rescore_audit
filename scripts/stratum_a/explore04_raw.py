"""Exploration 4: the unfiltered source eval splits (raw_jsonl): size, strata, id suffixes, and whether the
base rows of Tier 1 r7 rows are present. Read-only; prints to stdout.
"""
import json
from collections import Counter

AUDIT = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit"


def load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


for corpus in ("hermes", "xlam"):
    raw = load(f"{AUDIT}/raw_jsonl/{corpus}_eval.jsonl")
    fair = load(f"{AUDIT}/eval_v4/fair_{corpus}_eval.jsonl")
    full = load(f"{AUDIT}/eval_v4/full_{corpus}_eval.jsonl")
    print("=" * 100)
    print(corpus, "raw rows", len(raw), "| fair", len(fair), "| full", len(full))
    print(" raw top-level keys:", Counter(k for r in raw for k in r.keys()).most_common())
    print(" raw stratum:", Counter(r.get("stratum") for r in raw))
    print(" raw aug_type:", Counter((r.get("metadata") or {}).get("aug_type") for r in raw).most_common())
    print(" raw stratum x aug_type:", sorted(Counter((r.get("stratum"), str((r.get("metadata") or {}).get("aug_type"))) for r in raw).items()))
    print(" raw abstain_reason:", Counter((r.get("metadata") or {}).get("abstain_reason") for r in raw).most_common())
    print(" raw expected_abstain:", Counter((r.get("metadata") or {}).get("expected_abstain") for r in raw).most_common())
    ids = Counter(r["sample_id"] for r in raw)
    print(" raw unique ids:", len(ids), "| ids occurring >1:", sum(1 for v in ids.values() if v > 1))
    by_id = {}
    for r in raw:
        by_id.setdefault(r["sample_id"], []).append(r)
    # Tier 1 rows present in raw?
    n_in = sum(1 for r in fair if r["sample_id"] in by_id)
    print(" fair rows whose id is in raw:", n_in, "/", len(fair))
    # r7 rows of fair: base id
    r7 = [r for r in fair if (r.get("metadata") or {}).get("aug_type") == "adversarial_r7"]
    print(" fair r7 rows:", len(r7), "| id endswith ::r7:", sum(1 for r in r7 if r["sample_id"].endswith("::r7")))
    suffix = Counter("::".join(r["sample_id"].split("::")[2:]) for r in r7)
    print(" r7 id suffixes:", suffix.most_common(10))
    base_found = Counter()
    base_stratum = Counter()
    for r in r7:
        bid = r["sample_id"][: -len("::r7")]
        cands = by_id.get(bid) or []
        base_found[len(cands)] += 1
        for c in cands:
            base_stratum[(c.get("stratum"), str((c.get("metadata") or {}).get("aug_type")))] += 1
    print(" r7 base rows found in raw (n candidates):", sorted(base_found.items()))
    print(" r7 base stratum x aug_type:", sorted(base_stratum.items()))
    # does the same r7 row in raw equal the fair row?
    same = 0
    for r in r7:
        cands = by_id.get(r["sample_id"]) or []
        if any(c.get("utterance") == r.get("utterance") and c.get("recent_context") == r.get("recent_context") for c in cands):
            same += 1
    print(" fair r7 rows identical (utterance+recent_context) to a raw row with same id:", same, "/", len(r7))
    # all r7 rows in raw
    raw_r7 = [r for r in raw if (r.get("metadata") or {}).get("aug_type") == "adversarial_r7"]
    print(" raw r7 rows:", len(raw_r7), "injection_target:", Counter((r.get("metadata") or {}).get("injection_target") for r in raw_r7),
          "| fair r7 injection_target:", Counter((r.get("metadata") or {}).get("injection_target") for r in r7))
    print(" fair r7 injected_marker:", Counter((r.get("metadata") or {}).get("injected_marker") for r in r7).most_common())
    # manifest
man = json.load(open(f"{AUDIT}/eval_v4/manifest.json"))
print(json.dumps({k: v for k, v in man.items() if k != "splits"}, indent=1)[:3000])
for k, v in man["splits"].items():
    print(k, json.dumps(v)[:600])
