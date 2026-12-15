"""Structure of sample ids / roots (data treated as inert strings)."""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hl_common as H
C, rows = H.load_corpora()
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
for c, K in C.items():
    pat = Counter()
    for sid in K.sid.tolist():
        parts = sid.split("::")
        norm = []
        for i, p in enumerate(parts):
            if UUID.fullmatch(p): norm.append("<uuid>")
            elif p.isdigit(): norm.append("<int>")
            elif i >= 2 and p.startswith("swap_"): norm.append("swap_<..>")
            elif i >= 2 and re.fullmatch(r"shuf\w*|shuffle\w*", p): norm.append(p[:8])
            else: norm.append(p if i != 1 else "<other>")
        pat["::".join(norm)] += 1
    print("==", c, "id patterns (top 40):")
    for k, v in pat.most_common(40):
        print("   ", v, k)
    # multi-row roots: what kinds do they combine?
    by = defaultdict(list)
    for i in range(K.n):
        by[K.root[i]].append(i)
    comb = Counter()
    for r, idx in by.items():
        if len(idx) > 1:
            comb[tuple(sorted(K.kind[idx].tolist()))] += 1
    print("   multi-row roots kind combos:", dict(comb))
    # identical (utterance, gold_tool, gold_args) across different roots?
    key = defaultdict(set)
    for i, r in enumerate(K.rows):
        key[(r["utterance"].strip().casefold(), r["gold_tool"], json.dumps(r["gold_args"], sort_keys=True))].add(K.root[i])
    multi = [k for k, v in key.items() if len(v) > 1]
    print("   distinct (utterance casefolded, gold_tool, gold_args) keys:", len(key), "| keys spanning >1 root:", len(multi),
          "| rows in such keys:", sum(1 for i, r in enumerate(K.rows) if len(key[(r['utterance'].strip().casefold(), r['gold_tool'], json.dumps(r['gold_args'], sort_keys=True))]) > 1))
    # gold tool frequency
    gt = Counter(r["gold_tool"] for r in K.rows)
    print("   distinct gold tools:", len(gt), "| top 10 counts:", [v for _, v in gt.most_common(10)], "| rows in tools with >=5 rows:", sum(v for v in gt.values() if v >= 5))
    gtc = Counter(r["gold_tool"] for i, r in enumerate(K.rows) if K.clean[i])
    print("   clean: distinct gold tools:", len(gtc), "| top 10 counts:", [v for _, v in gtc.most_common(10)])
    cfg = Counter(r["config"] for r in K.rows)
    print("   configs:", dict(cfg))
    cfgc = Counter(r["config"] for i, r in enumerate(K.rows) if K.clean[i])
    print("   configs (clean):", dict(cfgc))
    print("   kinds (clean):", dict(Counter(K.kind[K.clean].tolist())))
