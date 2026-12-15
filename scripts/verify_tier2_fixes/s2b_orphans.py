"""Why do some paraphrase rows lack a byte-identical parent? Also inspect the 5 Hermes rows with no word changed."""
import sys as _s; _s.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes"); from vlib import *  # noqa
import collections
sq = lambda s: "".join(str(s).lower().split())
J = lambda o: json.dumps(o, sort_keys=True, ensure_ascii=False, default=str)
def canon_tools(ts):   # order-free view of tools: sort tools, params, enums
    o = []
    for t in ts:
        ps = [dict(p, enum=sorted(map(str, p["enum"])) if p.get("enum") else p.get("enum")) for p in t["parameters"]]
        o.append(J(dict(t, parameters=sorted(map(J, ps)))))
    return sorted(o)
for c in ("hermes", "xlam"):
    para = read_jsonl(f"{EVAL}/full_{c}_test_ood_para.jsonl")
    src = {"ID": read_jsonl(f"{EVAL}/full_{c}_eval.jsonl"), "UN": read_jsonl(f"{EVAL}/full_{c}_test_ood_schema.jsonl")}
    raw = {"rawID": read_jsonl(f"{RAW}/{c}_eval.jsonl"), "rawUN": read_jsonl(f"{RAW}/{c}_test_ood_schema.jsonl")}
    print(c, {k: len(v) for k, v in {**src, **raw}.items()})
    full = lambda r: (sq(r["utterance"]), J(r["ground_truth_calls"]), J(r["tools"]), J(r["recent_context"]), r["current_time_iso"])
    S = {full(r) for v in src.values() for r in v}
    R = {full(r) for v in raw.values() for r in v}
    ofree = lambda r: (sq(r["utterance"]), J(r["ground_truth_calls"]), tuple(canon_tools(r["tools"])), tuple(sorted(map(J, r["recent_context"]))))
    SO = {ofree(r) for v in src.values() for r in v}
    orph = [r for r in para if full(r) not in S]
    print(c, "orphans vs filtered files", len(orph), "| of these found in the unfiltered source splits", sum(full(r) in R for r in orph),
          "| found after ignoring tool/parameter/enum/context order", sum(ofree(r) in SO for r in orph))
    print("   chains", collections.Counter(tuple(r["metadata"]["aug_chain"]) for r in orph), "strata", collections.Counter(r["stratum"] for r in orph))
    byid = collections.defaultdict(list)
    for k, v in {**src, **raw}.items():
        for r in v: byid[r["sample_id"]].append((k, r))
    why = collections.Counter()
    for r in orph:
        pid = r["sample_id"][:-6]
        cands = [(k, x) for k, x in byid[pid]]
        d = []
        for k, x in cands:
            diff = [f for f in ("utterance", "ground_truth_calls", "tools", "recent_context", "current_time_iso") if (sq(x[f]) != sq(r[f]) if f == "utterance" else J(x[f]) != J(r[f]))]
            if "tools" in diff and canon_tools(x["tools"]) == canon_tools(r["tools"]): diff[diff.index("tools")] = "tools(order only)"
            d.append(f"{k}:{x['stratum']}:{(x['metadata'] or {}).get('aug_type')}:{'+'.join(diff) or 'same'}")
        why[" | ".join(sorted(d)) or "id not found"] += 1
    for k, v in why.most_common(12): print("   ", v, k)
    if c == "hermes":
        P = {(r["sample_id"],) + full(r): r for v in src.values() for r in v}
        shown = 0
        for r in para:
            p = P.get((r["sample_id"][:-6],) + full(r))
            if p and p["utterance"].split() == r["utterance"].split():
                shown += 1
                i = next((i for i, (a, b) in enumerate(zip(p["utterance"], r["utterance"])) if a != b), None)
                print("   no word changed:", r["sample_id"], "chain", r["metadata"]["aug_chain"], "first char diff", i, repr(p["utterance"][max(0, (i or 0) - 15):(i or 0) + 15]), "->", repr(r["utterance"][max(0, (i or 0) - 15):(i or 0) + 15]), "len", len(p["utterance"]), len(r["utterance"]))
        print("   rows shown", shown)
