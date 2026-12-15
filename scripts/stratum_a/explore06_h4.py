"""Exploration 6: why A_clean rows are stratum A - h4_reasons per row / per parameter, declared parameter
types of the failing parameters, and a first mechanical look at whether the failing gold value is present in
the input in another surface form.  Read-only; prints to stdout.
"""
import json
import sys
from collections import Counter

sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts")
import rescore_lib as L  # noqa: E402
from spancall.data.flatten import flatten_args  # noqa: E402

AUDIT = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit"


def load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


for corpus in ("hermes", "xlam"):
    rows = load(f"{AUDIT}/eval_v4/fair_{corpus}_eval.jsonl")
    A = [r for r in rows if r["stratum"] == "A" and L.classify_eval_cohort(r) == "A_clean"]
    print("=" * 100)
    print(corpus, "A_clean", len(A))
    print(" abstain_reason:", Counter((r["metadata"] or {}).get("abstain_reason") for r in A))
    per_param = Counter()
    row_sets = Counter()
    n_fail_hist = Counter()
    n_params_hist = Counter()
    types = Counter()
    extra_keys = Counter()
    for r in A:
        md = r["metadata"]
        h4 = md.get("h4_reasons") or {}
        for k, v in h4.items():
            per_param[str(v)] += 1
        bad = {k: v for k, v in h4.items() if v != "OK"}
        row_sets[tuple(sorted(set(str(v) for v in bad.values())))] += 1
        n_fail_hist[len(bad)] += 1
        n_params_hist[len(h4)] += 1
        gt = r["ground_truth_calls"][0]
        tool = next(t for t in r["tools"] if t["name"] == gt["tool_name"])
        pmap = {p["name"]: p for p in tool.get("parameters") or []}
        op = tool.get("object_paths")
        args = flatten_args(gt["arguments"], op) if op else gt["arguments"]
        for k, v in bad.items():
            p = pmap.get(k)
            if k == "__render_error__":
                extra_keys["__render_error__"] += 1
                continue
            val = args.get(k, "<<MISSING>>")
            vt = "missing" if (isinstance(val, str) and val == "<<MISSING>>") else type(val).__name__
            types[(str(v), (p or {}).get("param_type") if p else "<<not in schema>>", bool((p or {}).get("enum")), vt)] += 1
    print(" per-parameter h4 reason counts:", per_param.most_common())
    print(" per-row set of non-OK reasons:", row_sets.most_common())
    print(" n failing params per row:", sorted(n_fail_hist.items()))
    print(" n params (h4 keys) per row:", sorted(n_params_hist.items()))
    print(" extra:", extra_keys)
    print(" failing params by (reason, declared type, has enum, gold python type):")
    for k, v in types.most_common(40):
        print("    ", k, v)
    # tool keys
    print(" tool keys:", Counter(k for r in A for t in r["tools"] for k in t.keys()))
    print(" param keys:", Counter(k for r in A for t in r["tools"] for p in (t.get("parameters") or []) for k in p.keys()))
    print(" gold tool == json_output:", sum(1 for r in A if r["ground_truth_calls"][0]["tool_name"] == "json_output"))
    print(" gold tool has object_paths:", sum(1 for r in A if next(t for t in r["tools"] if t["name"] == r["ground_truth_calls"][0]["tool_name"]).get("object_paths")))
