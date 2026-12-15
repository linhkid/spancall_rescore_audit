"""Exploration 5: is every para row a one-word case toggle of its parent? (scratch)"""
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rescore_lib as L

def chain(r): return tuple(L.aug_chain(r))
def tools_sig(r): return json.dumps(r.get("tools"), sort_keys=False, ensure_ascii=False)
def tools_sig_sorted(r):
    # order-insensitive signature
    def norm(o):
        if isinstance(o, dict): return {k: norm(v) for k, v in sorted(o.items())}
        if isinstance(o, list): return sorted((norm(x) for x in o), key=lambda z: json.dumps(z, sort_keys=True, ensure_ascii=False))
        return o
    return json.dumps(norm(r.get("tools")), sort_keys=True, ensure_ascii=False)

for corpus in ("hermes", "xlam"):
    fro = {role: L.load_jsonl(L.EVAL / f"full_{corpus}_{name}.jsonl") for role, name in (("id", "eval"), ("unseen", "test_ood_schema"), ("para", "test_ood_para"))}
    idx = {}
    for role in ("id", "unseen"):
        for i, r in enumerate(fro[role]):
            idx[(str(r["sample_id"]), chain(r))] = (role, i, r)
    stats = Counter(); ex = []
    for r in fro["para"]:
        sid = str(r["sample_id"]); ch = chain(r)
        role, i, p = idx[(sid[: -len("::case")], ch[:-1])]
        wu, wp = r["utterance"].split(), p["utterance"].split()
        diff = [(a, b) for a, b in zip(wp, wu) if a != b] if len(wu) == len(wp) else None
        if diff is None:
            stats["word_count_differs"] += 1; ex.append((sid, p["utterance"][:200], r["utterance"][:200]))
        else:
            stats[f"n_words_changed={len(diff)}"] += 1
            if len(diff) == 1:
                a, b = diff[0]
                if a.lower() == b.lower():
                    if a == a.lower() and b == a.upper(): stats["toggle lower->UPPER"] += 1
                    elif a == a.upper() and b == a.lower(): stats["toggle UPPER->lower"] += 1
                    else: stats["case change other"] += 1
                else:
                    stats["one word changed, not case-only"] += 1; ex.append((sid, a, b))
            elif len(diff) == 0:
                ex.append((sid, "IDENTICAL words", r["utterance"] == p["utterance"]))
        stats["utterance string identical"] += int(r["utterance"] == p["utterance"])
        stats["whitespace-only differences beyond toggle"] += int(" ".join(wp) != p["utterance"])
        stats["gold identical"] += int(r["ground_truth_calls"] == p["ground_truth_calls"])
        stats["tools identical (order-sensitive)"] += int(tools_sig(r) == tools_sig(p))
        stats["tools identical (order-insensitive)"] += int(tools_sig_sorted(r) == tools_sig_sorted(p))
        stats["recent_context identical"] += int(r["recent_context"] == p["recent_context"])
        stats["stratum identical"] += int(r["stratum"] == p["stratum"])
        stats["current_time identical"] += int(r.get("current_time_iso") == p.get("current_time_iso"))
        stats[f"parent role={role}"] += 1
        stats[f"parent stratum={p['stratum']} child={r['stratum']}"] += 1
        # is the toggled word inside a gold value?
    print("=" * 100); print(corpus, "para rows:", len(fro["para"]))
    for k, v in sorted(stats.items()): print(f"   {k:50s} {v}")
    for e in ex[:8]: print("   EX:", e)
