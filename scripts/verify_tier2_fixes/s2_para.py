"""Part 2: are the paraphrase rows case-toggled copies of ID / unseen rows, and does correctness change?"""
import sys as _s; _s.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes"); from vlib import *  # noqa
import collections, pickle
tabs = pickle.load(open(OUT + "/tabs.pkl", "rb"))
sq = lambda s: "".join(str(s).lower().split())            # ignore case and all whitespace
J = lambda o: json.dumps(o, sort_keys=True, ensure_ascii=False, default=str)
res = {}
for c in ("hermes", "xlam"):
    para = read_jsonl(f"{EVAL}/full_{c}_test_ood_para.jsonl")
    pid = read_jsonl(f"{EVAL}/full_{c}_eval.jsonl")
    uns = read_jsonl(f"{EVAL}/full_{c}_test_ood_schema.jsonl")
    preds = {b: read_jsonl(PRED[b] % f"full_{c}_test_ood_para") for b in PRED}
    ppar = {(src, b): read_jsonl(PRED[b] % f"full_{c}_{src}") for b in PRED for src in ("eval", "test_ood_schema")}
    keys = {
        "utt": lambda r: sq(r["utterance"]),
        "utt+gold": lambda r: (sq(r["utterance"]), sq(J(r["ground_truth_calls"]))),
        "utt+gold+tools+ctx (case/space-insensitive)": lambda r: (sq(r["utterance"]), sq(J(r["ground_truth_calls"])), sq(J(r["tools"])), sq(J(r["recent_context"]))),
        "utt(ci)+gold,tools,ctx,time byte-identical": lambda r: (sq(r["utterance"]), J(r["ground_truth_calls"]), J(r["tools"]), J(r["recent_context"]), r["current_time_iso"]),
    }
    n = len(para)
    out = {"n": n}
    for lab, f in keys.items():
        A, B = collections.defaultdict(list), collections.defaultdict(list)
        for i, r in enumerate(pid): A[f(r)].append(i)
        for i, r in enumerate(uns): B[f(r)].append(i)
        ina = [f(r) in A for r in para]; inb = [f(r) in B for r in para]
        out[lab] = dict(any=sum(x or y for x, y in zip(ina, inb)), id=sum(ina), unseen=sum(inb), both=sum(x and y for x, y in zip(ina, inb)))
        print(c, lab, out[lab], "of", n)
    # ---- strict parent by id: strip exactly one trailing ::case, then match full content
    f = keys["utt(ci)+gold,tools,ctx,time byte-identical"]
    P = collections.defaultdict(list)
    for src, rows in (("eval", pid), ("test_ood_schema", uns)):
        for i, r in enumerate(rows): P[(r["sample_id"],) + f(r)].append((src, i))
    nopar = 0; multi = 0; incons = 0; src_ct = collections.Counter(); ndiff = collections.Counter(); exact_same = 0; par_str = collections.Counter(); st = collections.Counter()
    pairs = []
    for j, r in enumerate(para):
        assert r["sample_id"].endswith("::case")
        m = P.get((r["sample_id"][:-6],) + f(r), [])
        if not m:
            nopar += 1; continue
        multi += len(m) > 1
        src, i = m[0]
        src_ct[src] += 1
        pr = (pid if src == "eval" else uns)[i]
        st[(pr["stratum"], r["stratum"])] += 1
        a, b = pr["utterance"].split(), r["utterance"].split()
        ndiff[sum(x != y for x, y in zip(a, b)) if len(a) == len(b) else "len"] += 1
        exact_same += pr["utterance"] == r["utterance"]
        for bb in PRED:
            sig = {J([ppar[(s, bb)][k]["hit"], ppar[(s, bb)][k]["tool_name"], ppar[(s, bb)][k]["payload"]]) for s, k in m}
            incons += len(sig) > 1
        pairs.append((j, src, i))
    print(c, "id+content parent found", len(pairs), "/", n, "no parent", nopar, "rows with >1 identical parent", multi,
          "(parents disagree on prediction:", incons, ")", "source", dict(src_ct), "strata (parent,toggled)", dict(st))
    print(c, "words differing between parent and toggled utterance", dict(ndiff), "utterances byte-identical", exact_same)
    out.update(parent_by_id=len(pairs), src=dict(src_ct), words_changed={str(k): v for k, v in ndiff.items()})
    tp, te, tu = tabs[f"full_{c}_test_ood_para"], tabs[f"full_{c}_eval"], tabs[f"full_{c}_test_ood_schema"]
    for lab, g in (("F", lambda t, p: t["stratum"] == "F" and p["stratum"] == "F"), ("clean", lambda t, p: t["clean"] and p["clean"]),
                   ("all rows", lambda t, p: True)):
        for b in PRED:
            for met in ("_com", "_off", "_hit"):
                N = r2w = w2r = same_r = 0
                for j, src, i in pairs:
                    t = tp[j]; p = (te if src == "eval" else tu)[i]
                    if not g(t, p): continue
                    N += 1; x, y = p[b + met], t[b + met]
                    r2w += x and not y; w2r += y and not x; same_r += x and y
                out[f"{lab}|{b}{met}"] = dict(n=N, parent_right_toggled_wrong=r2w, parent_wrong_toggled_right=w2r, changed=r2w + w2r)
                print(f"  {c} {lab:8s} {b}{met} pairs {N}: changed {r2w+w2r} ({100*(r2w+w2r)/N:.2f}%)  right->wrong {r2w}  wrong->right {w2r}  parent acc {(r2w+same_r)/N:.4f} toggled acc {(w2r+same_r)/N:.4f}")
            # any difference at all in the committed call
            N = dif = 0
            for j, src, i in pairs:
                t = tp[j]; p = (te if src == "eval" else tu)[i]
                if not g(t, p): continue
                N += 1
                q1, q2 = preds[b][j], ppar[(src, b)][i]
                dif += J([q1["hit"], q1["tool_name"], q1["payload"] if q1["hit"] else None]) != J([q2["hit"], q2["tool_name"], q2["payload"] if q2["hit"] else None])
            print(f"  {c} {lab:8s} {b} committed output differs at all in {dif}/{N} = {100*dif/N:.2f}%")
    res[c] = out
dump("s2_para.json", res)
