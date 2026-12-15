"""Check my own scoring by a second route before comparing with anything."""
import sys, json, collections
sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_core")
from core_lib import *
from spancall.eval.toolcall.evaluator import ToolCallEvaluator
from spancall.eval.hybrid_fill import merge_router_schema
from spancall.eval.llm_parity import merge_with_fallback

V = json.load(open(OUT + "core_values.json"))
C = {c: Corpus(c) for c in CORPORA}
bad = 0
for c, D in C.items():
    for m in D.systems:
        ev = ToolCallEvaluator().evaluate(D.samples, D.pred[m]).metrics_by_stratum["F"]
        # official exact, and committed-only = hit_rate * precision_at_hit
        a, b = ev["exact_payload_match"], ev["hit_rate"] * ev["precision_at_hit"]
        ok = abs(a - D.off[m].mean()) < 1e-12 and abs(b - D.com[m].mean()) < 1e-12
        bad += not ok
        print(c, SHORT.get(m, m), "repo official %.4f committed %.4f" % (a, b), "mine %.4f %.4f" % (D.off[m].mean(), D.com[m].mean()), "OK" if ok else "DIFF")
print("evaluator mismatches:", bad)

# Router by the repository's merge (by-id merge; last duplicate wins) against my per-row router
for c, D in C.items():
    ids = D.sid
    for b in BB:
        lean = {p["sample_id"]: p for p in D.pred[b]}
        for m in LLMS[:2]:
            llm = {p["sample_id"]: p for p in D.pred[m]}
            mr, nf = merge_with_fallback(lean, llm, ids)
            ms = merge_router_schema(D.samples, lean, llm)
            e1 = ToolCallEvaluator().evaluate(D.samples, [mr[i] for i in ids]).metrics_by_stratum["F"]
            e2 = ToolCallEvaluator().evaluate(D.samples, [ms[i] for i in ids]).metrics_by_stratum["F"]
            mine1 = np.where(D.to_llm(b, False), D.com[m], D.com[b]).mean()
            mine2 = np.where(D.to_llm(b, True), D.com[m], D.com[b]).mean()
            print(c, b, SHORT[m], "router repo(by id) %.4f mine(by row) %.4f | +schema repo %.4f mine %.4f" % (e1["exact_payload_match"], mine1, e2["exact_payload_match"], mine2))

# leak: independent string route - whole context, any key, balanced JSON decode of the arguments object
dec = json.JSONDecoder()
for c, D in C.items():
    alt = []
    for r, t, g in zip(D.raw, D.gold_tool, D.gold):
        f = False
        for x in r["recent_context"]:
            v = str(x["value"])
            p = 0
            while True:
                p = v.find('{"', p)
                if p < 0: break
                try: o, e = dec.raw_decode(v[p:])
                except Exception: p += 1; continue
                if isinstance(o, dict) and o.get("name") == t and o.get("arguments") == g: f = True
                p += e
        alt.append(f)
    alt = np.array(alt)
    noctx = np.array([len(r["recent_context"]) == 0 for r in D.raw])
    print(c, "leak by string route", int(alt.sum()), "disagree", int((alt != D.leak).sum()), "| rows without any context", int(noctx.sum()),
          "| clean == (no context and not swap):", bool((D.clean == (noctx & ~D.swap)).all()))
    # position of the leaked call and whether it is the first call of the conversation
    pos = collections.Counter()
    for i in np.flatnonzero(D.leak):
        cc = D.ctx_calls[i]
        k = [j for j, (_, n, a) in enumerate(cc) if n == D.gold_tool[i] and a == D.gold[i]]
        pos[(k[0], len(cc))] += 1
    print("   (index of the gold call among context calls, number of context calls):", pos.most_common(10))
    # swap: exactly two keys change and the exchange is an involution
    st = collections.Counter()
    for i in np.flatnonzero(D.swap):
        g, g2 = D.gold[i], D.gold_swapped[i]
        neg = set((D.raw[i]["metadata"].get("swap_negatives") or {}))
        a = {k for k in g if g[k] != g2[k]}
        st[("changed", len(a), "matches swap_negatives", a == neg or (len(a) == 0))] += 1
    print("   swap keys:", dict(st))
