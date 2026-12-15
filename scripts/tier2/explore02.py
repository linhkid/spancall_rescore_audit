"""Exploration 2: look at a few rows (data only) to understand fields."""
import json, sys
from collections import Counter
sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts")
import rescore_lib as L

def show(r, maxlen=600):
    d = dict(r)
    d["tools"] = [ {"name": t.get("name"), "n_params": len(t.get("parameters") or []), "keys": sorted(t.keys())} for t in (r.get("tools") or [])]
    s = json.dumps(d, ensure_ascii=False, default=str)
    print(s[:maxlen*6])
    print("-"*80)

for sp in ["full_hermes_test_ood_para", "full_xlam_test_ood_para"]:
    rows = L.load_jsonl(L.EVAL / f"{sp}.jsonl")
    print("=" * 100); print(sp)
    seen = Counter()
    for r in rows:
        ch = json.dumps((r.get("metadata") or {}).get("aug_chain"))
        if seen[ch] < 1:
            seen[ch] += 1
            show(r)
    print("paraphrase_source types:", Counter(type((r.get("metadata") or {}).get("paraphrase_source")).__name__ for r in rows))
    print("paraphrase_source examples:", [ (r["sample_id"], (r.get("metadata") or {}).get("paraphrase_source")) for r in rows[:6]])
    print("split field:", Counter(str(r.get("split")) for r in rows))
for sp in ["full_hermes_eval", "full_hermes_test_ood_schema", "full_xlam_eval", "full_xlam_test_ood_schema"]:
    rows = L.load_jsonl(L.EVAL / f"{sp}.jsonl")
    print("=" * 100); print(sp)
    print("split field:", Counter(str(r.get("split")) for r in rows))
    print("paraphrase_source examples:", [ (r["sample_id"], (r.get("metadata") or {}).get("paraphrase_source")) for r in rows if (r.get("metadata") or {}).get("paraphrase_source")][:4])
    print("h4_reasons examples:", Counter(json.dumps((r.get("metadata") or {}).get("h4_reasons")) for r in rows).most_common(8))
    print("abstain_reason:", Counter(str((r.get("metadata") or {}).get("abstain_reason")) for r in rows).most_common(8))
    print("swap_negatives example:", [ (r["sample_id"], (r.get("metadata") or {}).get("swap_negatives")) for r in rows if (r.get("metadata") or {}).get("swap_negatives")][:3])
