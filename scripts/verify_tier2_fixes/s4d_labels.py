"""My labels, by reading, for every Tier 1 xLAM F row that is still not right after the default repair (written before opening the claims file)."""
import sys as _s; _s.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_tier2_fixes"); from vlib import *  # noqa
import collections
LEG = {
 "D": "an argument whose value the user states was left at the schema default; nothing else wrong",
 "D+W": "as D, and another argument received a wrong value (usually a neighbouring number)",
 "D+X": "as D, and a value was given for an argument the gold omits (reading supported by the text)",
 "T": "as D, but the stated value is a decimal and the parameter is declared integer, so it cannot legally be filled",
 "T/D": "one decimal-for-integer argument and one plain missed argument, both left at the default",
 "X": "only difference is an extra value that the text supports (gold arguably incomplete)",
 "X-": "only difference is an extra value the text does not support",
 "WT": "different tool chosen",
}
ub = "D D+W D T D D D D D+W D D+W D D X D D D+X D+W D T D D D D D T T T/D T D D+W D+W D T D D D+W D D D T D D D+W D+W D".split()
mb = "D+W T D D D D D D+W D D D+W X D+W D+X D+W D+W X- T D D D+W D T T T/D T D D+W D T D D D D D T D D D+W D".split()
R = json.load(open(OUT + "/s4_type_mismatch.json"))
res = {}
for b, lab in (("ub", ub), ("mb", mb)):
    rows = R[f"fair_xlam_eval|{b}|F"]["wrong_rows"]
    assert len(rows) == len(lab), (b, len(rows), len(lab))
    L = [dict(n=f"{b}{i:02d}", sid=r["sid"], tool=r["tool"], kind=r["kind"], label=x) for i, (r, x) in enumerate(zip(rows, lab))]
    if b == "ub": L.append(dict(n="ub46", sid="xlam::20170::case", tool="search", kind="case", label="WT"))
    c = collections.Counter(x["label"] for x in L)
    kept = sum(v for k, v in c.items() if k in ("D", "D+W", "D+X", "T", "T/D"))
    res[b] = dict(total=len(L), counts=dict(c), stated_value_left_at_default=kept, labels=L)
    print(b, "rows read", len(L), dict(c), "| stated value left at the default in", kept)
dump("labels_type_mismatch.json", dict(legend=LEG, **res))
