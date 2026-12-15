"""Attack: is xLAM unseen >= ID because the rows are easier? Compare difficulty, stratify, standardise."""
import sys as _s; _s.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes"); from vlib import *  # noqa
import collections, pickle
from vlib import _deep_equal
ok = SchemaValidator._type_ok
tabs = pickle.load(open(OUT + "/tabs.pkl", "rb"))
NUM = re.compile(r"[-+]?\d[\d,]*\.?\d*")
def bt(p):
    t = (p.param_type or "string").lower()
    return t
def feats(s, raw, r):
    sc = find_tool_schema(s, r["gold_tool"]); g = r["gold"]; ps = {p.name: p for p in sc.parameters}
    u = raw["utterance"]
    def isdef(k): return k in ps and not ps[k].required and ps[k].default is not None and _deep_equal(g[k], ps[k].default)
    need = [k for k in g if not isdef(k)]
    ty = collections.Counter(bt(ps[k]) if k in ps else "?" for k in need)
    num = [k for k in need if k in ps and bt(ps[k]) in ("integer", "number")]
    allnum = sum(bt(p) in ("integer", "number") for p in sc.parameters)
    lit = sum(str(g[k]).lower().replace(",", "") in u.lower().replace(",", "") for k in need)
    return dict(n_tools=len(s.tools), n_params=len(sc.parameters), n_required=sum(p.required for p in sc.parameters),
                n_gold=len(g), n_need=len(need), n_opt_left=len(sc.parameters) - len(need), words=len(u.split()),
                tool_chars=len(json.dumps(raw["tools"])), gold_tool_chars=len(json.dumps([t for t in raw["tools"] if t["name"] == r["gold_tool"]])),
                numbers_in_text=len(NUM.findall(u)), need_numeric=len(num), need_string=ty["string"], need_bool=ty["boolean"],
                same_type_rivals=max([c for c in collections.Counter(bt(p) for p in sc.parameters).values()] or [0]),
                need_literal_share=lit / len(need) if need else 1.0, any_nonliteral=float(lit < len(need)),
                mistyped_default=float(any(p.default is not None and not ok(p, p.default) for p in sc.parameters)),
                has_enum=float(any(p.enum for p in sc.parameters)), single_int_tool=float(len(sc.parameters) == 1 and bt(sc.parameters[0]) in ("integer", "number")),
                ctx=len(raw["recent_context"] or []))
rowsets = {}
for c, sp in (("xlam ID", "full_xlam_eval"), ("xlam unseen", "full_xlam_test_ood_schema"), ("hermes ID", "full_hermes_eval"), ("hermes unseen", "full_hermes_test_ood_schema")):
    samples, raw = load_samples(f"{EVAL}/{sp}.jsonl")
    for r in tabs[sp]:
        if r["clean"]: r["f"] = feats(samples[r["i"]], raw[r["i"]], r)
    rowsets[c] = [r for r in tabs[sp] if r["clean"]]
res = {}
for corp in ("xlam", "hermes"):
    A = [r for r in rowsets[corp + " ID"] if r["cx"] == "normal"]; B = [r for r in rowsets[corp + " unseen"] if r["cx"] == "normal"]
    Aall = rowsets[corp + " ID"]; Ball = rowsets[corp + " unseen"]
    print(f"\n=== {corp}: clean rows ID {len(Aall)} unseen {len(Ball)}; all-scalar ID {len(A)} unseen {len(B)}")
    print(f"{'feature':22s} {'ID clean':>10s} {'ID scalar':>10s} {'uns clean':>10s} {'uns scalar':>10s}   std.diff(scalar)")
    for k in A[0]["f"]:
        a0, a, b0, b = (np.array([r["f"][k] for r in X], float) for X in (Aall, A, Ball, B))
        sd = np.sqrt((a.var() + b.var()) / 2) or 1
        res.setdefault(corp, {})[k] = [a0.mean(), a.mean(), b0.mean(), b.mean(), (b.mean() - a.mean()) / sd]
        print(f"{k:22s} {a0.mean():10.3f} {a.mean():10.3f} {b0.mean():10.3f} {b.mean():10.3f}   {(b.mean()-a.mean())/sd:+.2f}   medians {np.median(a):.0f} / {np.median(b):.0f}")
    for lab, X in (("ID", A), ("unseen", B)):
        print("  kinds", lab, dict(collections.Counter(r["kind"] for r in X)), "n_need dist", sorted(collections.Counter(min(r["f"]["n_need"], 5) for r in X).items()))
        t = collections.Counter(r["gold_tool"] for r in X); m = t.most_common()
        print(f"  {lab}: gold tools {len(t)}, source examples {len({r['cluster'] for r in X})}, rows in top 10 tools {sum(v for _, v in m[:10])/len(X):.3f}; top: {m[:8]}")
pickle.dump(tabs, open(OUT + "/tabs_f.pkl", "wb"))
dump("s5_difficulty_means.json", res)
