"""Build the canonical per-row table for Tier 1 (both corpora, 1,735 rows each) and validate it
against the official baseline reproduction.

Output: out/tier1_rows.jsonl  (one JSON object per eval row; see README in out/ for fields)
Usage:  <python> -I -B build_rows.py
"""
from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rescore_lib as L  # noqa: E402

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def parse_ctx_calls(text: str):
    """Parse <tool_call> blocks inside a context row (JSON or python-literal dicts)."""
    out = []
    for body in TOOL_CALL_RE.findall(text or ""):
        obj = None
        try:
            obj = json.loads(body)
        except Exception:
            try:
                obj = ast.literal_eval(body)
            except Exception:
                obj = None
        if isinstance(obj, dict):
            name = obj.get("name") or obj.get("function")
            args = obj.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    try:
                        args = ast.literal_eval(args)
                    except Exception:
                        args = None
            out.append((str(name) if name is not None else None, args if isinstance(args, dict) else {}))
    return out


def val_in_text(v, text_cf: str) -> bool:
    if isinstance(v, bool) or v is None or isinstance(v, (list, dict)):
        return False
    forms = {str(v)}
    if isinstance(v, float) and v.is_integer():
        forms.add(str(int(v)))
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        try:
            forms.add(f"{int(v):,}") if float(v).is_integer() else None
        except Exception:
            pass
    return any(f.casefold() in text_cf for f in forms if f)


def sys_record(sample, pred, schema, *, swapped_gold=None, unflat=False):
    r = L.score_one(sample, pred)
    hit = bool(r["hit"])
    payload = pred.get("payload")
    gt_tool, gt_payload = r["gt_tool"], r["gt_payload"]
    tool_ok = (r["tool_name"] == gt_tool)
    rec = {
        "hit": hit,
        "tool": r["tool_name"],
        "status": pred.get("status"),
        "reason": pred.get("abstain_reason"),
        "conf": pred.get("confidence"),
        "margin": pred.get("joint_margin"),
        "payload": payload,
        "eq": bool(r["payload_equal"]),
        "correct": bool(r["correct"]),          # official flag (no hit requirement)
        "ok": bool(hit and r["correct"]),       # committed-only exact match
        "ok_strict": bool(hit and tool_ok and L.payload_equal_strict(gt_payload, payload, schema)),
    }
    if swapped_gold is not None:
        rec["ok_swapfix"] = bool(hit and tool_ok and L.payload_equal(swapped_gold, payload, schema))
        rec["ok_swapfix_strict"] = bool(hit and tool_ok and L.payload_equal_strict(swapped_gold, payload, schema))
    if unflat:
        up = L.unflatten_payload(sample, r["tool_name"], payload)
        rec["dotted"] = bool(isinstance(payload, dict) and any("." in str(k) for k in payload))
        rec["ok_unflat"] = bool(hit and tool_ok and L.payload_equal(gt_payload, up, schema))
        if swapped_gold is not None:
            rec["ok_unflat_swapfix"] = bool(hit and tool_ok and L.payload_equal(swapped_gold, up, schema))
    return rec


def main():
    out_path = L.OUT / "tier1_rows.jsonl"
    L.OUT.mkdir(parents=True, exist_ok=True)
    n_written = 0
    agg = {}
    with open(out_path, "w", encoding="utf-8") as fh:
        for split in L.TIER1:
            samples, raws = L.load_split(split)
            ids = [s.sample_id for s in samples]
            cnt = Counter(ids)
            seen = set()
            sc_rows = {k: L.sc_pred_rows(k, split) for k in L.SC_MODELS}
            sc_by_id = {k: {str(r["sample_id"]): r for r in v} for k, v in sc_rows.items()}
            aligned = {k: [str(r["sample_id"]) for r in v] == ids for k, v in sc_rows.items()}
            print(f"[{split}] rows={len(ids)} unique_ids={len(cnt)} sc_file_row_aligned={aligned}")
            llm = {s: L.llm_preds_by_id(s, split) for s in L.LLM_SLUGS}
            print(f"[{split}] llm rows:", {L.LLM_SHORT[s]: len(v) for s, v in llm.items()})
            for i, (s, raw) in enumerate(zip(samples, raws)):
                sid = s.sample_id
                gt_tool, gt_args = L.gold_call(raw)
                schema = L.gt_schema_of(s)
                kind = L.kind_of(raw)
                sw = L.swapped_gold_args(raw) if kind == "swap" else None
                md = raw.get("metadata") or {}
                rc = raw.get("recent_context") or []
                ctx_calls = []
                for r in rc:
                    if str(r.get("key", "")).startswith("reply_"):
                        ctx_calls.extend(parse_ctx_calls(str(r.get("value") or "")))
                utt = str(raw.get("utterance") or "")
                utt_cf = utt.casefold()
                ctx_cf = " \n ".join(str(r.get("value") or "") for r in rc).casefold()
                scal = {k: v for k, v in gt_args.items() if not isinstance(v, (list, dict, bool)) and v is not None}
                in_utt = {k: val_in_text(v, utt_cf) for k, v in scal.items()}
                in_ctx = {k: val_in_text(v, ctx_cf) for k, v in scal.items()}
                row = {
                    "split": split,
                    "corpus": "hermes" if "hermes" in split else "xlam",
                    "row_idx": i,
                    "sample_id": sid,
                    "root": L.root_id(sid),
                    "dup_id": cnt[sid] > 1,
                    "first_of_id": sid not in seen,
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
                    "swap_pair": list(L.swap_pair(raw)) if kind == "swap" and L.swap_pair(raw) else None,
                    "gold_args_swapped": sw,
                    "sys": {},
                }
                seen.add(sid)
                for k in L.SC_MODELS:
                    p_off = sc_by_id[k].get(sid) or L.empty_pred(sid)      # official: by id, last wins
                    p_row = sc_rows[k][i] if aligned[k] else p_off          # corrected: this row's own prediction
                    rec = sys_record(s, p_row, schema, swapped_gold=sw)
                    off = L.score_one(s, p_off)
                    rec["off_hit"] = bool(off["hit"]); rec["off_correct"] = bool(off["correct"])
                    rec["partial"] = p_row.get("payload_partial")
                    sch_pred_off = L.find_tool_schema(s, p_off.get("tool_name"))
                    sch_pred_row = L.find_tool_schema(s, p_row.get("tool_name"))
                    rec["off_rs_gate"] = bool(L.is_complex_tool(sch_pred_off))
                    rec["rs_gate"] = bool(L.is_complex_tool(sch_pred_row))
                    row["sys"][k] = rec
                for slug in L.LLM_SLUGS:
                    p = llm[slug].get(sid) or L.empty_pred(sid)
                    rec = sys_record(s, p, schema, swapped_gold=sw, unflat=True)
                    feats = p.get("features") or {}
                    rec["tok_in"] = feats.get("prompt_tokens"); rec["tok_out"] = feats.get("completion_tokens")
                    rec["llm_error"] = feats.get("llm_error")
                    row["sys"][L.LLM_SHORT[slug]] = rec
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                n_written += 1
                # aggregates for validation (official definitions)
                for name, rec in row["sys"].items():
                    a = agg.setdefault((split, name), Counter())
                    st = row["stratum"]
                    off_c = rec.get("off_correct", rec["correct"]); off_h = rec.get("off_hit", rec["hit"])
                    a["n"] += 1; a[f"n_{st}"] += 1
                    a[f"correct_{st}"] += int(off_c); a[f"hit_{st}"] += int(off_h)
                    a["correct_all"] += int(off_c)
                # routers (official composition)
                for k in L.SC_MODELS:
                    scr = row["sys"][k]
                    for slug in L.LLM_SLUGS:
                        lr = row["sys"][L.LLM_SHORT[slug]]
                        st = row["stratum"]
                        use_llm = not scr["off_hit"]
                        c = lr["correct"] if use_llm else scr["off_correct"]; h = lr["hit"] if use_llm else True
                        a = agg.setdefault((split, f"router:{L.SC_MODELS[k]}+{slug}"), Counter())
                        a["n"] += 1; a[f"n_{st}"] += 1; a[f"correct_{st}"] += int(c); a[f"hit_{st}"] += int(h); a["correct_all"] += int(c)
                        use_llm = (not scr["off_hit"]) or scr["off_rs_gate"]
                        c = lr["correct"] if use_llm else scr["off_correct"]; h = lr["hit"] if use_llm else True
                        a = agg.setdefault((split, f"router_schema:{L.SC_MODELS[k]}+{slug}"), Counter())
                        a["n"] += 1; a[f"n_{st}"] += 1; a[f"correct_{st}"] += int(c); a[f"hit_{st}"] += int(h); a["correct_all"] += int(c)
    print("wrote", out_path, "rows:", n_written)

    # ---- validate against the official baseline reproduction
    base = json.load(open(L.OUT / "baseline_repro.json"))["tier1_headline"]
    name_map = {"mb": L.SC_MODELS["mb"], "ub": L.SC_MODELS["ub"]}
    name_map.update({v: f"llm:{k}" for k, v in L.LLM_SHORT.items()})
    worst = Counter(); n_cmp = 0
    for (split, name), a in agg.items():
        sysname = name_map.get(name, name)
        b = next((r for r in base if r["split"] == split and r["system"] == sysname), None)
        if b is None:
            print("NO BASELINE ROW FOR", split, sysname); continue
        n_cmp += 1
        mine = {
            "exact_F": a["correct_F"] / a["n_F"], "hit_F": a["hit_F"] / a["n_F"],
            "false_hit_A": a["hit_A"] / a["n_A"], "exact_all": a["correct_all"] / a["n"],
        }
        for c, v in mine.items():
            worst[c] = max(worst[c], abs(v - float(b[c])))
    print(f"validation: compared {n_cmp} system x corpus rows against the official reproduction")
    print("   max |diff|:", {k: round(v, 12) for k, v in worst.items()})


if __name__ == "__main__":
    main()
