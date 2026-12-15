"""Exploration 1: abstain reason distribution for SpanCall in Tier 1 (from tier1_rows.jsonl)."""
import json, re, sys
from collections import Counter
AUDIT = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit"
rows = [json.loads(l) for l in open(f"{AUDIT}/out/tier1_rows.jsonl", encoding="utf-8")]
print("rows", len(rows))
def norm_reason(r):
    if r is None:
        return "None"
    r = str(r)
    if r.startswith("low_joint_margin"):
        return "low_joint_margin"
    if r.startswith("schema_invalid: type_mismatch"):
        return "schema_invalid: type_mismatch"
    if r.startswith("schema_invalid: missing_required"):
        return "schema_invalid: missing_required"
    if r.startswith("schema_invalid: enum_mismatch"):
        return "schema_invalid: enum_mismatch"
    if r.startswith("schema_invalid"):
        return "schema_invalid: other"
    if r.startswith("cast_failed"):
        return "cast_failed"
    if r.startswith("pointer_collapse"):
        return "pointer_collapse"
    return r[:40]
for corpus in ("hermes", "xlam"):
    for k in ("ub", "mb"):
        for st in ("F", "A"):
            c = Counter(); n = 0; nh = 0
            stc = Counter()
            for r in rows:
                if r["corpus"] != corpus or r["stratum"] != st:
                    continue
                n += 1
                s = r["sys"][k]
                if s["hit"]:
                    nh += 1
                    c["HIT"] += 1
                else:
                    c[norm_reason(s["reason"])] += 1
                    stc[s["status"]] += 1
            print(corpus, k, st, "n", n, "hit", nh, dict(c.most_common()), dict(stc))
# margin distribution for low_joint_margin
for corpus in ("hermes", "xlam"):
    for k in ("ub", "mb"):
        z = Counter()
        for r in rows:
            if r["corpus"] != corpus:
                continue
            s = r["sys"][k]
            if (not s["hit"]) and str(s["reason"]).startswith("low_joint_margin"):
                m = s["margin"]
                key = (r["stratum"], "==0" if m == 0 else ("<0" if m < 0 else ("tiny<1e-9" if m < 1e-9 else "(0,0.02)")))
                z[key] += 1
                z[(r["stratum"], "payload_is_None" if s["payload"] is None else "payload_present")] += 1
        print("LJM", corpus, k, dict(sorted(z.items(), key=str)))
# reasons sample
ex = Counter()
for r in rows:
    for k in ("ub", "mb"):
        s = r["sys"][k]
        if not s["hit"] and s["reason"]:
            ex[re.sub(r"[0-9.]+<", "X<", str(s["reason"]))[:80]] += 1
for a, b in ex.most_common(60):
    print(b, a)
