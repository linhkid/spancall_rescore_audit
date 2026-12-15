"""Part 1: Tier 2 accuracy, unseen minus ID, complexity shares, gold-tool overlap."""
import collections
import pickle

import numpy as np

import sys as _s; _s.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes"); from vlib import *  # noqa

tabs = {}
for sp in T1 + T2:
    samples, raw, preds, rows = build(sp)
    tabs[sp] = rows
with open(OUT + "/tabs.pkl", "wb") as fh:
    pickle.dump(tabs, fh)

res = {}
print("=== row accounting")
for sp, rows in tabs.items():
    F = [r for r in rows if r["stratum"] == "F"]
    c = collections.Counter(r["kind"] for r in F)
    acc = dict(n=len(rows), F=len(F), swapF=c["swap"],
               leaked_F_strict=sum(r["leak_strict"] for r in F), leaked_F_deep=sum(r["leak_deep"] for r in F),
               leaked_F_pay=sum(r["leak_pay"] for r in F),
               leaked_nonswap=sum(r["leaked"] and r["kind"] != "swap" for r in F),
               clean=sum(r["clean"] for r in rows), clean_normal=sum(r["clean"] and r["cx"] == "normal" for r in rows),
               kindsF=dict(c), tc_blocks=sum(r["n_tc"] for r in rows), tc_bad=sum(r["n_tc_bad"] for r in rows),
               no_schema=sum(not r["has_schema"] for r in rows),
               clusters_F=len({r["cluster"] for r in F}), clusters_clean=len({r["cluster"] for r in rows if r["clean"]}))
    for lab, sub in (("all", rows), ("F", F), ("cleanF", [r for r in rows if r["clean"]])):
        acc["complex_" + lab] = (sum(r["cx"] == "complex" for r in sub), len(sub),
                                 round(sum(r["cx"] == "complex" for r in sub) / len(sub), 4))
    res.setdefault("rows", {})[sp] = acc
    print(sp, acc)

print("\n=== official exact on F, against the paper table (sanity)")
for sp in T2:
    F = [r for r in tabs[sp] if r["stratum"] == "F"]
    print(sp, {b: tuple(round(x, 4) if isinstance(x, float) else x for x in wstat(F, b + "_off")) for b in ("ub", "mb")})

subsets = {
    "allF": lambda r: r["stratum"] == "F",
    "clean": lambda r: r["clean"],
    "clean_scalar": lambda r: r["clean"] and r["cx"] == "normal",
    "clean_complex": lambda r: r["clean"] and r["cx"] == "complex",
}
rng = np.random.default_rng(20260112)
print("\n=== committed-only exact")
boots = {}
for sp in T2 + T1:
    for lab, f in subsets.items():
        sub = [r for r in tabs[sp] if f(r)]
        if not sub:
            print(f"{sp:30s} {lab:14s} EMPTY (0 rows)")
            continue
        for b in ("ub", "mb"):
            k, n, a = wstat(sub, b + "_com")
            ko, _, ao = wstat(sub, b + "_off")
            bt = boot_matrix(sub, b + "_com", rng)
            boots[(sp, lab, b)] = bt
            lo, hi = ci(bt)
            res.setdefault("acc", {}).setdefault(sp, {}).setdefault(lab, {})[b] = dict(
                k=k, n=n, acc=a, lo=lo, hi=hi, k_off=ko, acc_off=ao)
            print(f"{sp:30s} {lab:14s} {b} {k}/{n} = {a:.4f} [{lo:.4f},{hi:.4f}]  official {ko}/{n} = {ao:.4f}")

print("\n=== unseen/para minus ID (unpaired cluster bootstrap, 10,000)")
for lab in subsets:
    for b in ("ub", "mb"):
        for tgt in ("test_ood_schema", "test_ood_para"):
            d = {}
            if any(lab not in res["acc"].get(f"full_{c}_{t}", {}) for c in ("hermes", "xlam") for t in (tgt, "eval")):
                print(f"{tgt:16s} {lab:14s} {b} undefined for at least one corpus (empty subset)")
                if tgt == "test_ood_schema" and lab == "clean_complex":
                    c = "hermes"
                    pt = res["acc"][f"full_{c}_{tgt}"][lab][b]["acc"] - res["acc"][f"full_{c}_eval"][lab][b]["acc"]
                    bt = boots[(f"full_{c}_{tgt}", lab, b)] - boots[(f"full_{c}_eval", lab, b)]
                    lo, hi = ci(bt)
                    print(f"{tgt:16s} {lab:14s} {b} {c:7s} {100*pt:+.2f} pp [{100*lo:+.2f},{100*hi:+.2f}]")
                continue
            for c in ("hermes", "xlam"):
                pt = res["acc"][f"full_{c}_{tgt}"][lab][b]["acc"] - res["acc"][f"full_{c}_eval"][lab][b]["acc"]
                bt = boots[(f"full_{c}_{tgt}", lab, b)] - boots[(f"full_{c}_eval", lab, b)]
                d[c] = (pt, bt)
            mac = (np.mean([d["hermes"][0], d["xlam"][0]]), (d["hermes"][1] + d["xlam"][1]) / 2)
            for c, (pt, bt) in list(d.items()) + [("macro", mac)]:
                lo, hi = ci(bt)
                res.setdefault("diff", {}).setdefault(tgt, {}).setdefault(lab, {}).setdefault(b, {})[c] = (float(pt), lo, hi)
                print(f"{tgt:16s} {lab:14s} {b} {c:7s} {100*pt:+.2f} pp [{100*lo:+.2f},{100*hi:+.2f}]")

print("\n=== shared source examples between ID and unseen (clusters)")
for c in ("hermes", "xlam"):
    A = {r["cluster"] for r in tabs[f"full_{c}_eval"]}
    B = {r["cluster"] for r in tabs[f"full_{c}_test_ood_schema"]}
    P = {r["cluster"] for r in tabs[f"full_{c}_test_ood_para"]}
    print(c, "ID", len(A), "unseen", len(B), "ID&unseen", len(A & B), "para", len(P), "para&ID", len(P & A),
          "para&unseen", len(P & B), "para neither", len(P - A - B))

print("\n=== gold-tool overlap unseen vs ID")
for c in ("hermes", "xlam"):
    ID, UN = tabs[f"full_{c}_eval"], tabs[f"full_{c}_test_ood_schema"]
    for lab, f in (("all", lambda r: True), ("F", lambda r: r["stratum"] == "F"), ("clean", lambda r: r["clean"])):
        tid = {r["gold_tool"] for r in ID if f(r)}
        tun = {r["gold_tool"] for r in UN if f(r)}
        o = tid & tun
        nrow = sum(r["gold_tool"] in o for r in UN if f(r))
        tot = sum(1 for r in UN if f(r))
        res.setdefault("overlap", {}).setdefault(c, {})[lab] = dict(id_tools=len(tid), un_tools=len(tun), both=len(o),
                                                                    un_rows_overlap=nrow, un_rows=tot)
        print(c, lab, "ID tools", len(tid), "unseen tools", len(tun), "both", len(o),
              f"({len(o)/len(tun):.3f} of unseen tools) unseen rows on overlapping tools {nrow}/{tot} = {nrow/tot:.4f}")
    # ID set defined on ALL ID rows (widest) and on clean ID rows
    for idlab, f in (("ID-all", lambda r: True), ("ID-F", lambda r: r["stratum"] == "F"), ("ID-clean", lambda r: r["clean"])):
        tid = {r["gold_tool"] for r in ID if f(r)}
        for b in ("ub", "mb"):
            for scal in (False, True):
                cl = [r for r in UN if r["clean"] and (not scal or r["cx"] == "normal")]
                ov = [r for r in cl if r["gold_tool"] in tid]
                no = [r for r in cl if r["gold_tool"] not in tid]
                a, bb = wstat(ov, b + "_com"), wstat(no, b + "_com")
                res["overlap"][c].setdefault("acc", {})[f"{idlab}|{b}|{'scalar' if scal else 'clean'}"] = dict(over=a, non=bb)
                print(f"  {c} tools seen in {idlab:8s} {b} {'scalar' if scal else 'clean '} overlapping {a[0]}/{a[1]} = {a[2]:.4f}  "
                      f"non-overlapping {bb[0]}/{bb[1]} = {bb[2]:.4f}")
dump("s1_accuracy.json", res)
