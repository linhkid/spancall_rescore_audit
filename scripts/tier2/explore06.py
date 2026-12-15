"""Exploration 6: the para rows whose tools differ from the parent's (scratch)."""
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rescore_lib as L

def chain(r): return tuple(L.aug_chain(r))
def diff(a, b, path=""):
    out = []
    if type(a) != type(b): return [(path, "type", type(a).__name__, type(b).__name__)]
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a: out.append((path + "/" + k, "only_child", None, str(b[k])[:80]))
            elif k not in b: out.append((path + "/" + k, "only_parent", str(a[k])[:80], None))
            else: out += diff(a[k], b[k], path + "/" + k)
    elif isinstance(a, list):
        if len(a) != len(b): out.append((path, "len", len(a), len(b)))
        else:
            for i, (x, y) in enumerate(zip(a, b)): out += diff(x, y, f"{path}[{i}]")
    elif a != b: out.append((path, "value", str(a)[:100], str(b)[:100]))
    return out

for corpus in ("hermes", "xlam"):
    fro = {role: L.load_jsonl(L.EVAL / f"full_{corpus}_{name}.jsonl") for role, name in (("id", "eval"), ("unseen", "test_ood_schema"), ("para", "test_ood_para"))}
    idx = {}
    for role in ("id", "unseen"):
        for i, r in enumerate(fro[role]): idx[(str(r["sample_id"]), chain(r))] = (role, i, r)
    kinds = Counter(); shown = 0
    for r in fro["para"]:
        sid = str(r["sample_id"]); ch = chain(r)
        role, i, p = idx[(sid[: -len("::case")], ch[:-1])]
        if r["tools"] != p["tools"]:
            d = diff(p["tools"], r["tools"])
            kinds[(ch, tuple(sorted({(x[0].split("[")[0] + "/" + x[0].rsplit("/", 1)[-1], x[1]) for x in d})))] += 1
            if shown < 4:
                shown += 1; print(corpus, sid, ch, role); [print("     ", x) for x in d[:6]]
    print(corpus, "tools-diff kinds:")
    for k, v in kinds.most_common(12): print("   ", v, k)
    # target_spans / metadata differences
    md = Counter()
    for r in fro["para"]:
        sid = str(r["sample_id"]); ch = chain(r)
        role, i, p = idx[(sid[: -len("::case")], ch[:-1])]
        for k in sorted(set(r) | set(p)):
            if r.get(k) != p.get(k): md[k] += 1
    print(corpus, "fields differing parent vs child:", dict(md))
