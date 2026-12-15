"""Exploration 4: parent linkage of the "paraphrase" rows (scratch)."""
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rescore_lib as L

RAW = L.AUDIT / "raw_jsonl"
def chain(r): return tuple(L.aug_chain(r))
for corpus in ("hermes", "xlam"):
    fro = {role: L.load_jsonl(L.EVAL / f"full_{corpus}_{name}.jsonl") for role, name in (("id", "eval"), ("unseen", "test_ood_schema"), ("para", "test_ood_para"))}
    raw = {role: L.load_jsonl(RAW / f"{corpus}_{name}.jsonl") for role, name in (("id", "eval"), ("unseen", "test_ood_schema"), ("para", "test_ood_para"))}
    print("=" * 100); print(corpus, {k: len(v) for k, v in fro.items()}, "raw", {k: len(v) for k, v in raw.items()})
    for role in ("id", "unseen", "para"):
        for nm, src in (("frozen", fro), ("raw", raw)):
            c = Counter((str(r["sample_id"]), chain(r)) for r in src[role])
            print(f"  {nm:6s} {role:6s}: rows={len(src[role])} unique (id,chain)={len(c)} max mult={max(c.values())}", "chains:", dict(Counter(chain(r) for r in src[role])))
    # frozen rows subset of raw rows? positions
    for role in ("id", "unseen", "para"):
        rawkeys = Counter(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in raw[role])
        nin = sum(1 for r in fro[role] if rawkeys[json.dumps(r, sort_keys=True, ensure_ascii=False)] > 0)
        print(f"  frozen {role} rows found verbatim in raw {role}: {nin}/{len(fro[role])}")
    # parent lookup
    idx = {}
    for role in ("id", "unseen"):
        for nm, src in (("frozen", fro), ("raw", raw)):
            for i, r in enumerate(src[role]):
                idx.setdefault((nm, str(r["sample_id"]), chain(r)), []).append((role, i))
    res = Counter()
    for r in fro["para"]:
        sid = str(r["sample_id"]); ch = chain(r)
        assert sid.endswith("::case") and ch[-1] == "paraphrase_f"
        pid = sid[: -len("::case")]; pch = ch[:-1]
        f = idx.get(("frozen", pid, pch), []); rw = idx.get(("raw", pid, pch), [])
        res[("frozen:" + "+".join(sorted({x[0] for x in f})) if f else "frozen:none", "raw:" + "+".join(sorted({x[0] for x in rw})) if rw else "raw:none", len(f), len(rw))] += 1
    for k, v in sorted(res.items(), key=lambda kv: -kv[1]):
        print("   parent location:", k, v)
    # same question for the raw para rows
    res = Counter()
    for r in raw["para"]:
        sid = str(r["sample_id"]); ch = chain(r)
        pid = sid[: -len("::case")]; pch = ch[:-1]
        f = idx.get(("frozen", pid, pch), []); rw = idx.get(("raw", pid, pch), [])
        res[("frozen:" + "+".join(sorted({x[0] for x in f})) if f else "frozen:none", "raw:" + "+".join(sorted({x[0] for x in rw})) if rw else "raw:none", len(r.get("ground_truth_calls") or []))] += 1
    for k, v in sorted(res.items(), key=lambda kv: -kv[1]):
        print("   RAW para parent location (.., n_gt_calls):", k, v)
