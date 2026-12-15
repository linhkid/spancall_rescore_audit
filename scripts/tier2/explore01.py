"""Exploration 1: structure of the six Tier 2 files (no scoring)."""
import json, sys
from collections import Counter
sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts")
import rescore_lib as L

SPLITS = L.TIER2[:6]
for sp in SPLITS:
    rows = L.load_jsonl(L.EVAL / f"{sp}.jsonl")
    print("=" * 100)
    print(sp, "rows", len(rows))
    print(" top-level keys:", Counter(k for r in rows for k in r.keys()).most_common())
    print(" metadata keys:", Counter(k for r in rows for k in (r.get("metadata") or {}).keys()).most_common())
    print(" stratum:", Counter(str(r.get("stratum")) for r in rows))
    print(" kind:", Counter(L.kind_of(r) for r in rows))
    print(" kind x stratum:", Counter((L.kind_of(r), str(r.get("stratum"))) for r in rows))
    print(" aug_type:", Counter(str((r.get("metadata") or {}).get("aug_type")) for r in rows).most_common())
    print(" aug_chain:", Counter(json.dumps((r.get("metadata") or {}).get("aug_chain")) for r in rows).most_common(20))
    print(" config:", Counter(str((r.get("metadata") or {}).get("config")) for r in rows).most_common())
    print(" source_dataset:", Counter(str(r.get("source_dataset")) for r in rows).most_common())
    ids = [str(r["sample_id"]) for r in rows]
    c = Counter(ids)
    print(" unique ids:", len(c), " ids occurring >1:", sum(1 for v in c.values() if v > 1), " max mult:", max(c.values()))
    print(" n id parts:", Counter(len(i.split("::")) for i in ids))
    # id suffix patterns
    def suffix(i):
        parts = i.split("::")
        out = []
        for p in parts[2:]:
            if p.startswith("swap_"): out.append("swap_*")
            elif p.startswith("shuffle"): out.append("shuffle*")
            elif p.startswith("t") and p[1:].isdigit(): out.append("tN")
            elif p.isdigit(): out.append("N")
            else: out.append(p[:14])
        return "::".join(out)
    print(" id suffix patterns:", Counter(suffix(i) for i in ids).most_common(30))
    print(" first 3 ids:", ids[:3])
    print(" n_recent>0:", sum(1 for r in rows if (r.get("recent_context") or [])), " ctx keys:", Counter(str(x.get("key")).split("_")[0] for r in rows for x in (r.get("recent_context") or [])).most_common())
    print(" n gt calls:", Counter(len(r.get("ground_truth_calls") or []) for r in rows))
