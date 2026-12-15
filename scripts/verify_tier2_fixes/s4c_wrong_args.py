"""For the not-right repaired rows: declared type of each wrong argument, is the gold value type-legal, is it literally in the text?
Also: score the swap rows against the swapped gold."""
import sys as _s; _s.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes"); from vlib import *  # noqa
import collections, pickle
from vlib import _deep_equal
src = open("/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes/s4_type_mismatch.py").read()
exec(src[src.index("ok = SchemaValidator"):src.index("res = {}")])
tabs = pickle.load(open(OUT + "/tabs.pkl", "rb"))
def swapped(sid, gold):
    part = sid.split("::swap_", 1)[1].split("::")[0]
    for a in gold:
        if part.startswith(a + "_") and part[len(a) + 1:] in gold:
            b = part[len(a) + 1:]; g = dict(gold); g[a], g[b] = gold[b], gold[a]; return g
    return None
def intext(v, utt):
    u = utt.lower().replace(",", "")
    c = {str(v).lower()}
    if isinstance(v, float) and v.is_integer(): c.add(str(int(v)))
    if isinstance(v, bool): return False
    return any(re.search(r"(?<![\w.])" + re.escape(x) + r"(?![\w]|\.\d)", u) for x in c)
out = {}
for sp in ("fair_xlam_eval", "full_xlam_eval", "full_xlam_test_ood_schema"):
    samples, raw = load_samples(f"{EVAL}/{sp}.jsonl")
    for b in PRED:
        P = read_jsonl(PRED[b] % sp); c = collections.Counter(); rowc = collections.Counter(); sw = collections.Counter(); nsw = 0; det = []
        for r in tabs[sp]:
            if r["stratum"] != "F" or not str(r[b + "_reason"] or "").startswith("schema_invalid: type_mismatch"): continue
            p, s = P[r["i"]], samples[r["i"]]; fx, info, sc = simulate(p, s); t = p["tool_name"] == r["gold_tool"]
            e = t and payload_equal(r["gold"], fx, sc)
            if r["kind"] == "swap":
                g2 = swapped(r["sid"], r["gold"]); nsw += 1
                e2 = t and g2 is not None and payload_equal(g2, fx, sc)
                sw[("stored gold right" if e else "stored gold wrong", "swapped gold right" if e2 else "swapped gold wrong")] += 1
            if e: continue
            if not t:
                rowc["wrong tool"] += 1
                if sp == "fair_xlam_eval": print("WRONG TOOL", b, r["sid"], raw[r["i"]]["utterance"][:200], "| gold", r["gold_tool"], r["gold"], "| pred", p["tool_name"], fx)
                continue
            q = {x.name: x for x in sc.parameters}; tags = set(); rec = []
            for k, how, a, g in diff(r["gold"], fx, sc):
                ty = base_type(q[k]) if k in q else "?"
                legal = ok(q[k], a) if k in q else None
                it = intext(a, raw[r["i"]]["utterance"])
                tag = ("default kept" if how.startswith("kept") else "extra value" if how.startswith("gave") else how) + (", gold value literally in text" if it else ", gold value not literal in text") + ("" if legal or how.startswith("gave") else ", gold value illegal for the declared type")
                c[tag] += 1; tags.add("default kept" if how.startswith("kept") else how); rec.append((k, ty, how[:22], a, g, "in text" if it else "not literal", "legal" if legal else "ILLEGAL"))
            rowc["at least one argument left at the default" if "default kept" in tags else "no default kept: " + "/".join(sorted(tags))] += 1
            det.append((r["sid"], rec))
        out[f"{sp}|{b}"] = dict(args=dict(c), rows=dict(rowc), swap={" & ".join(k): v for k, v in sw.items()}, n_swap=nsw)
        print("\n", sp, b, "row level", dict(rowc)); print("   argument level", dict(c)); print("   swap rows", nsw, {" & ".join(k): v for k, v in sw.items()})
        if sp == "fair_xlam_eval":
            for i, (sid, rec) in enumerate(det): print(f"   [{b}{i:02d}]", sid, rec)
dump("s4c_wrong_args.json", out)
