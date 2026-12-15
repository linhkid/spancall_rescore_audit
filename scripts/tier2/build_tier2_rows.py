"""Build the per-row table for the Tier 2 files (SpanCall predictions only) and validate it.

For every eval row of the six Tier 2 files (ID / unseen-schema / "paraphrase", Hermes + xLAM) this
writes the same attributes as the Tier 1 table (out/tier1_rows.jsonl) plus the SpanCall flags for
both backbones, using

  * the prediction stored on the SAME ROW of the prediction file (fields without prefix), and
  * the export's official mapping "by sample_id, last row wins" (fields with the off_ prefix).

Validation performed here (all printed and saved to out/tier2/build_validation.json):
  V1  prediction files are row-aligned with the eval files (same length, same sample_id sequence,
      same stratum sequence);
  V2  aggregating the off_* flags reproduces exact_F / hit_F / false_hit_A / exact_all of
      out/baseline_repro.json["tier2"] for all 8 Tier 2 files x 2 backbones;
  V3  running this very row builder on the two Tier 1 files reproduces every shared field of the
      already validated out/tier1_rows.jsonl (so the attributes are computed the same way).

Row helpers (context tool-call parser, per-system record) are imported from ../build_rows.py so
the definitions are literally the ones used for Tier 1.

Usage: <python> -I -B build_tier2_rows.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # .../rescore_audit/scripts
import rescore_lib as L  # noqa: E402
import build_rows as BR  # noqa: E402  (main() is guarded; importing runs nothing)

OUT = L.OUT / "tier2"
MAIN6 = L.TIER2[:6]
ADV2 = L.TIER2[6:]
SC = ["ub", "mb"]


def row_attrs(split: str, i: int, s, raw, cnt: Counter, seen: set, last_idx: dict) -> dict:
    """Attributes of one eval row; mirrors build_rows.main() field by field."""
    sid = s.sample_id
    gt_tool, gt_args = L.gold_call(raw)
    kind = L.kind_of(raw)
    sw = L.swapped_gold_args(raw) if kind == "swap" else None
    md = raw.get("metadata") or {}
    rc = raw.get("recent_context") or []
    ctx_calls = []
    for r in rc:
        if str(r.get("key", "")).startswith("reply_"):
            ctx_calls.extend(BR.parse_ctx_calls(str(r.get("value") or "")))
    utt = str(raw.get("utterance") or "")
    utt_cf = utt.casefold()
    ctx_cf = " \n ".join(str(r.get("value") or "") for r in rc).casefold()
    scal = {k: v for k, v in gt_args.items() if not isinstance(v, (list, dict, bool)) and v is not None}
    in_utt = {k: BR.val_in_text(v, utt_cf) for k, v in scal.items()}
    in_ctx = {k: BR.val_in_text(v, ctx_cf) for k, v in scal.items()}
    pair = L.swap_pair(raw) if kind == "swap" else None
    row = {
        "split": split,
        "corpus": "hermes" if "hermes" in split else "xlam",
        "row_idx": i,
        "sample_id": sid,
        "root": L.root_id(sid),
        "dup_id": cnt[sid] > 1,
        "first_of_id": sid not in seen,
        "last_of_id": last_idx[sid] == i,           # the row whose prediction the by-id mapping keeps
        "stratum": str(raw.get("stratum")),
        "cohort": L.classify_eval_cohort(raw),
        "complexity": L.classify_sample_complexity(raw),
        "kind": kind,
        "aug_chain": L.aug_chain(raw),
        "config": md.get("config") or ("xlam" if "xlam" in split else None),
        "n_tools": len(raw.get("tools") or []),
        "n_recent": len(rc),
        "n_prev_user_turns": sum(1 for r in rc if str(r.get("key", "")).startswith("turn_")),
        "n_reply_rows": sum(1 for r in rc if str(r.get("key", "")).startswith("reply_")),
        "n_ctx_tool_calls": len(ctx_calls),
        "ctx_has_gold_call": any(n == gt_tool and L._deep_equal(a, gt_args) for n, a in ctx_calls),
        "ctx_has_same_tool_call": any(n == gt_tool for n, a in ctx_calls),
        "n_scalar_args": len(scal),
        "n_scalar_args_in_utt": sum(in_utt.values()),
        "n_scalar_args_in_ctx": sum(in_ctx.values()),
        "utterance": utt,
        "gold_tool": gt_tool,
        "gold_args": gt_args,
        "swap_pair": list(pair) if pair else None,
        "gold_args_swapped": sw,
        "sys": {},
    }
    return row


def build_split(split: str, with_rows: bool = True):
    """-> (rows or None, validation dict, aggregate counters under the official mapping)."""
    samples, raws = L.load_split(split)
    ids = [s.sample_id for s in samples]
    assert ids == [str(r["sample_id"]) for r in raws]
    cnt = Counter(ids)
    last_idx = {sid: i for i, sid in enumerate(ids)}
    sc_rows = {k: L.sc_pred_rows(k, split) for k in SC}
    sc_by_id = {k: {str(r["sample_id"]): r for r in v} for k, v in sc_rows.items()}
    val = {"split": split, "n_rows": len(ids), "n_unique_ids": len(cnt),
           "n_ids_occurring_twice_or_more": sum(1 for v in cnt.values() if v > 1),
           "max_id_multiplicity": max(cnt.values())}
    for k in SC:
        pr = sc_rows[k]
        val[f"{k}_n_pred_rows"] = len(pr)
        val[f"{k}_same_length"] = len(pr) == len(ids)
        val[f"{k}_same_id_sequence"] = [str(r["sample_id"]) for r in pr] == ids
        val[f"{k}_same_stratum_sequence"] = [str(r.get("stratum")) for r in pr] == [str(r.get("stratum")) for r in raws]
        assert val[f"{k}_same_length"] and val[f"{k}_same_id_sequence"], f"{split}/{k} is not row-aligned"
    seen: set = set()
    rows = []
    agg = {k: Counter() for k in SC}
    for i, (s, raw) in enumerate(zip(samples, raws)):
        row = row_attrs(split, i, s, raw, cnt, seen, last_idx)
        seen.add(s.sample_id)
        schema = L.gt_schema_of(s)
        sw = row["gold_args_swapped"]
        for k in SC:
            p_off = sc_by_id[k].get(s.sample_id) or L.empty_pred(s.sample_id)   # official: by id, last wins
            p_row = sc_rows[k][i]                                              # this row's own prediction
            rec = BR.sys_record(s, p_row, schema, swapped_gold=sw)
            off = L.score_one(s, p_off)
            rec["off_hit"] = bool(off["hit"])
            rec["off_correct"] = bool(off["correct"])
            rec["partial"] = p_row.get("payload_partial")
            rec["off_rs_gate"] = bool(L.is_complex_tool(L.find_tool_schema(s, p_off.get("tool_name"))))
            rec["rs_gate"] = bool(L.is_complex_tool(L.find_tool_schema(s, p_row.get("tool_name"))))
            # does the by-id mapping hand this row a different stored prediction than its own?
            rec["off_pred_differs"] = bool(
                (p_off.get("hit"), p_off.get("tool_name"), L.dump(p_off.get("payload")))
                != (p_row.get("hit"), p_row.get("tool_name"), L.dump(p_row.get("payload"))))
            row["sys"][k] = rec
            a = agg[k]
            st = row["stratum"]
            a["n"] += 1
            a[f"n_{st}"] += 1
            a[f"off_correct_{st}"] += int(rec["off_correct"])
            a[f"off_hit_{st}"] += int(rec["off_hit"])
            a["off_correct_all"] += int(rec["off_correct"])
        if with_rows:
            rows.append(row)
    return (rows if with_rows else None), val, agg


def check_baseline(split: str, agg: dict, base: list) -> dict:
    out = {}
    for k in SC:
        b = next(r for r in base if r["split"] == split and r["system"] == L.SC_MODELS[k])
        a = agg[k]
        mine = {
            "n_total": a["n"], "n_F": a["n_F"],
            "exact_F": a["off_correct_F"] / a["n_F"] if a["n_F"] else 0.0,
            "hit_F": a["off_hit_F"] / a["n_F"] if a["n_F"] else 0.0,
            "false_hit_A": a["off_hit_A"] / a["n_A"] if a["n_A"] else 0.0,
            "exact_all": a["off_correct_all"] / a["n"],
        }
        diffs = {c: abs(float(mine[c]) - float(b[c])) for c in mine}
        out[k] = {"mine": mine, "baseline": {c: b[c] for c in mine}, "max_abs_diff": max(diffs.values())}
    return out


def validate_tier1() -> dict:
    """V3: rebuild the Tier 1 rows with this builder and diff against out/tier1_rows.jsonl."""
    ref = [json.loads(l) for l in open(L.OUT / "tier1_rows.jsonl", encoding="utf-8")]
    ref_by = {(r["split"], r["row_idx"]): r for r in ref}
    n_cmp = 0
    n_field_cmp = 0
    mism = Counter()
    for split in L.TIER1:
        rows, _, _ = build_split(split, with_rows=True)
        for row in rows:
            r = ref_by[(row["split"], row["row_idx"])]
            n_cmp += 1
            a = json.loads(json.dumps(row, ensure_ascii=False, default=str))   # same serialisation path
            for f, v in a.items():
                if f in ("sys", "last_of_id"):
                    continue
                n_field_cmp += 1
                if r.get(f) != v:
                    mism[f] += 1
            for k in SC:
                for f, v in a["sys"][k].items():
                    if f == "off_pred_differs":
                        continue
                    n_field_cmp += 1
                    if r["sys"][k].get(f) != v:
                        mism[f"sys.{k}.{f}"] += 1
    return {"rows_compared": n_cmp, "reference_rows": len(ref), "fields_compared": n_field_cmp,
            "mismatching_fields": dict(mism)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = json.load(open(L.OUT / "baseline_repro.json"))["tier2"]
    report = {"alignment": [], "baseline_check": {}, "tier1_rebuild_check": None}
    n_written = 0
    with open(OUT / "tier2_rows.jsonl", "w", encoding="utf-8") as fh:
        for split in MAIN6:
            rows, val, agg = build_split(split, with_rows=True)
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                n_written += 1
            report["alignment"].append(val)
            report["baseline_check"][split] = check_baseline(split, agg, base)
            print(f"[{split}] rows={val['n_rows']} unique_ids={val['n_unique_ids']} "
                  f"aligned(ub,mb)=({val['ub_same_id_sequence']},{val['mb_same_id_sequence']}) "
                  f"stratum_seq(ub,mb)=({val['ub_same_stratum_sequence']},{val['mb_same_stratum_sequence']}) "
                  f"max|diff| vs baseline: ub={report['baseline_check'][split]['ub']['max_abs_diff']:.2e} "
                  f"mb={report['baseline_check'][split]['mb']['max_abs_diff']:.2e}", flush=True)
    # adversarial files (all stratum A): validation only, no rows written
    for split in ADV2:
        _, val, agg = build_split(split, with_rows=False)
        report["alignment"].append(val)
        report["baseline_check"][split] = check_baseline(split, agg, base)
        print(f"[{split}] rows={val['n_rows']} unique_ids={val['n_unique_ids']} "
              f"aligned(ub,mb)=({val['ub_same_id_sequence']},{val['mb_same_id_sequence']}) "
              f"max|diff| vs baseline: ub={report['baseline_check'][split]['ub']['max_abs_diff']:.2e} "
              f"mb={report['baseline_check'][split]['mb']['max_abs_diff']:.2e}", flush=True)
    report["rows_written"] = n_written
    report["max_abs_diff_all_files"] = max(v[k]["max_abs_diff"] for v in report["baseline_check"].values() for k in SC)
    print("rows written:", n_written, "| worst |diff| vs baseline_repro.json over 8 files x 2 backbones:",
          report["max_abs_diff_all_files"])
    report["tier1_rebuild_check"] = validate_tier1()
    print("Tier 1 rebuild check:", report["tier1_rebuild_check"])
    json.dump(report, open(OUT / "build_validation.json", "w"), indent=1)
    print("wrote", OUT / "tier2_rows.jsonl", "and", OUT / "build_validation.json")


if __name__ == "__main__":
    main()
