"""Clean-row error taxonomy, scoring-rule sensitivity, dotted keys, no-call behaviour, Normal/Complex split, complementarity.
Outputs: out/final/{sensitivity,taxonomy,nocall,dotted,normal_complex,complementarity,clean_by_config_kind}.csv, spancall_wrong_values.csv
"""
import csv, json, re, sys
from collections import Counter
from pathlib import Path
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parent))
from rescore_paths import AUDIT as A
_ = A; OUT = A / "out/final"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rescore_lib as L
SC = ["ub", "mb"]; LLMS = ["gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]; SYS = SC + LLMS
rows = [json.loads(l) for l in open(A / "out/tier1_rows.jsonl", encoding="utf-8")]
schema = {}
for sp in L.TIER1:
    samples, _ = L.load_split(sp)
    for i, s in enumerate(samples): schema[(sp, i)] = L.gt_schema_of(s)
F = [r for r in rows if r["stratum"] == "F"]
def clean(r): return r["kind"] != "swap" and not r["ctx_has_gold_call"]
PUNCT = " \t\n\r\"'`.,;:!?()[]{}<>“”‘’"
def norm_s(x): return re.sub(r"\s+", " ", x).strip(PUNCT).casefold()
def eq_len(a, b):
    if isinstance(a, str) and isinstance(b, str):
        if L._deep_equal_strict(a, b): return True
        if norm_s(a) == norm_s(b): return True
        try: return float(a.replace(",", "").strip("$%€£ ")) == float(b.replace(",", "").strip("$%€£ "))
        except ValueError: return False
    if isinstance(a, list) and isinstance(b, list): return len(a) == len(b) and all(eq_len(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict): return set(a) == set(b) and all(eq_len(a[k], b[k]) for k in a)
    return L._deep_equal(a, b)
def lenient_ok(r, s):
    p = r["sys"][s]
    return bool(p["hit"] and p["tool"] == r["gold_tool"] and L.payload_equal_with(r["gold_args"], p["payload"], schema[(r["split"], r["row_idx"])], eq_len))
for r in F:
    for s in SYS: r["sys"][s]["ok_len"] = lenient_ok(r, s)
def write(name, rs):
    with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rs[0].keys())); w.writeheader(); w.writerows(rs)
SUB = {"F_all": lambda r: True, "F_clean": clean}
# 1 sensitivity
t = []
for c in ("hermes", "xlam"):
    for sn, f in SUB.items():
        R = [r for r in F if r["corpus"] == c and f(r)]
        for s in SYS:
            t.append({"corpus": c, "subset": sn, "n": len(R), "system": s, **{k: round(100*sum(r["sys"][s][k] for r in R)/len(R), 2) for k in ("ok", "ok_strict", "ok_len")}})
write("sensitivity.csv", t)
print("committed-only exact match under three string rules (repo / strict / lenient)")
for c in ("hermes", "xlam"):
    for sn in SUB:
        rs = [x for x in t if x["corpus"] == c and x["subset"] == sn]
        print(f" {c:6s} {sn:7s} n={rs[0]['n']:4d} " + "  ".join(f"{x['system']}:{x['ok']:.1f}/{x['ok_strict']:.1f}/{x['ok_len']:.1f}" for x in rs))
# 2 taxonomy on clean rows
def keyset(r, s):
    sch = schema[(r["split"], r["row_idx"])]
    return L.payload_equal_with(r["gold_args"], r["sys"][s]["payload"], sch, lambda a, b: True)
def cat(r, s):
    p = r["sys"][s]
    if not p["hit"]: return "no call"
    if p["tool"] != r["gold_tool"]: return "wrong tool"
    if p["ok"]: return "exact"
    return "wrong value" if keyset(r, s) else "different keys"
tx = []
for c in ("hermes", "xlam"):
    R = [r for r in F if r["corpus"] == c and clean(r)]
    for s in SYS:
        k = Counter(cat(r, s) for r in R)
        tx.append({"corpus": c, "n": len(R), "system": s, **{x: round(100*k[x]/len(R), 2) for x in ("exact", "no call", "wrong tool", "different keys", "wrong value")}})
write("taxonomy.csv", tx)
print("\nclean F rows: exact / no call / wrong tool / different keys / wrong value (%)")
for x in tx: print(f" {x['corpus']:6s} {x['system']:10s} n={x['n']:4d} {x['exact']:5.1f} / {x['no call']:4.1f} / {x['wrong tool']:4.1f} / {x['different keys']:4.1f} / {x['wrong value']:4.1f}")
# SpanCall wrong string values
wv = []
for r in F:
    if not clean(r): continue
    for s in SC:
        if cat(r, s) != "wrong value": continue
        for k, g in r["gold_args"].items():
            p = (r["sys"][s]["payload"] or {}).get(k)
            if p is None or L._deep_equal(g, p): continue
            if isinstance(g, str) and isinstance(p, str):
                a, b = g.strip().casefold(), p.strip().casefold()
                ty = "truncated (substring of gold)" if b in a else ("too long (contains gold)" if a in b else "other string")
            elif isinstance(g, (list, dict)): ty = "array/object value"
            else: ty = "number/boolean"
            wv.append({"corpus": r["corpus"], "system": s, "type": ty, "sample_id": r["sample_id"], "param": k, "gold": json.dumps(g, ensure_ascii=False), "pred": json.dumps(p, ensure_ascii=False), "utterance": r["utterance"][:220]})
write("spancall_wrong_values.csv", wv)
print("\nSpanCall wrong values on clean rows, by type")
for c in ("hermes", "xlam"):
    for s in SC:
        k = Counter(x["type"] for x in wv if x["corpus"] == c and x["system"] == s); n = sum(k.values())
        print(f" {c:6s} {s}: n={n} " + ", ".join(f"{a} {v} ({100*v/n:.0f}%)" for a, v in k.most_common()))
# 3 no-call
nc = []
G = {"F_all": lambda r: True, "F_leaked": lambda r: r["ctx_has_gold_call"], "F_not_leaked": lambda r: not r["ctx_has_gold_call"], "F_clean": clean, "F_swap": lambda r: r["kind"] == "swap"}
for c in ("hermes", "xlam"):
    for g, f in G.items():
        R = [r for r in F if r["corpus"] == c and f(r)]
        if R:
            for s in SYS: nc.append({"corpus": c, "subset": g, "n": len(R), "system": s, "no_call_pct": round(100*sum(not r["sys"][s]["hit"] for r in R)/len(R), 2)})
write("nocall.csv", nc)
print("\nno-call rate (%)")
for c in ("hermes", "xlam"):
    for g in G:
        rs = [x for x in nc if x["corpus"] == c and x["subset"] == g]
        if rs: print(f" {c:6s} {g:12s} n={rs[0]['n']:4d} " + "  ".join(f"{x['system']}:{x['no_call_pct']:.1f}" for x in rs))
# 4 dotted keys
d = []
AR = [r for r in rows if r["stratum"] == "A"]
for c in ("hermes", "xlam"):
    for g, R in (("F_all", [r for r in F if r["corpus"] == c]), ("F_clean", [r for r in F if r["corpus"] == c and clean(r)]), ("A", [r for r in AR if r["corpus"] == c])):
        for s in LLMS:
            d.append({"corpus": c, "subset": g, "n": len(R), "system": s, "dotted_rows": sum(r["sys"][s]["dotted"] for r in R), "ok_pct": round(100*sum(r["sys"][s]["ok"] for r in R)/len(R), 2),
                      "ok_renested_pct": round(100*sum(r["sys"][s]["ok_unflat"] for r in R)/len(R), 2)})
write("dotted.csv", d)
print("\neffect of re-nesting dotted LLM keys (pp gain)")
for c in ("hermes", "xlam"):
    for g in ("F_all", "F_clean", "A"):
        rs = [x for x in d if x["corpus"] == c and x["subset"] == g]
        print(f" {c:6s} {g:7s} " + "  ".join(f"{x['system']}:+{x['ok_renested_pct']-x['ok_pct']:.1f} ({x['dotted_rows']} rows)" for x in rs))
# 5 Normal vs Complex, config, kind on clean rows
nx = []
for c in ("hermes", "xlam"):
    for cx in ("normal", "complex"):
        R = [r for r in F if r["corpus"] == c and clean(r) and r["complexity"] == cx]
        for s in SYS: nx.append({"corpus": c, "complexity": cx, "n": len(R), "system": s, "ok_pct": round(100*sum(r["sys"][s]["ok"] for r in R)/max(len(R), 1), 2)})
write("normal_complex.csv", nx)
print("\nclean rows, Normal (all-scalar) vs Complex, committed-only exact (%)")
for c in ("hermes", "xlam"):
    for cx in ("normal", "complex"):
        rs = [x for x in nx if x["corpus"] == c and x["complexity"] == cx]
        print(f" {c:6s} {cx:8s} n={rs[0]['n']:4d} " + "  ".join(f"{x['system']}:{x['ok_pct']:.1f}" for x in rs))
ck = []
for c in ("hermes", "xlam"):
    for key in ("config", "kind"):
        for v in sorted({r[key] for r in F if r["corpus"] == c}):
            R = [r for r in F if r["corpus"] == c and clean(r) and r[key] == v]
            if R:
                for s in SYS: ck.append({"corpus": c, "by": key, "value": v, "n": len(R), "system": s, "ok_pct": round(100*sum(r["sys"][s]["ok"] for r in R)/len(R), 2)})
write("clean_by_config_kind.csv", ck)
print("\nclean rows by config / kind, committed-only exact (%)")
for c in ("hermes", "xlam"):
    for key in ("config", "kind"):
        for v in sorted({x["value"] for x in ck if x["corpus"] == c and x["by"] == key}):
            rs = [x for x in ck if x["corpus"] == c and x["by"] == key and x["value"] == v]
            print(f" {c:6s} {key}={v:26s} n={rs[0]['n']:4d} " + "  ".join(f"{x['system']}:{x['ok_pct']:.1f}" for x in rs))
# 6 complementarity
cp = []
for c in ("hermes", "xlam"):
    R = [r for r in F if r["corpus"] == c and clean(r)]; n = len(R)
    for sc in SC:
        for l in LLMS:
            k = Counter((r["sys"][sc]["ok"], r["sys"][l]["ok"]) for r in R)
            cp.append({"corpus": c, "backbone": sc, "llm": l, "n": n, "both": round(100*k[(True, True)]/n, 2), "only_spancall": round(100*k[(True, False)]/n, 2), "only_llm": round(100*k[(False, True)]/n, 2), "neither": round(100*k[(False, False)]/n, 2), "oracle": round(100*(n-k[(False, False)])/n, 2)})
write("complementarity.csv", cp)
print("\nclean rows: both / only SpanCall / only LLM / neither | oracle router ceiling (%)")
for x in cp: print(f" {x['corpus']:6s} {x['backbone']}+{x['llm']:10s} {x['both']:5.1f} / {x['only_spancall']:4.1f} / {x['only_llm']:5.1f} / {x['neither']:4.1f} | {x['oracle']:.1f}")
