"""Print a few swap rows (strings are inert data) to see what gold vs swapped gold look like,
and check against the base row in raw_jsonl when it is available."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hl_common as H
C, rows = H.load_corpora()
RAW = H.AUDIT / "raw_jsonl"
print("raw_jsonl files:", sorted(p.name for p in RAW.iterdir()))
def trunc(s, n=230):
    s = str(s).replace("\n", " ")
    return s if len(s) <= n else s[:n] + "..."
for c in ("xlam", "hermes"):
    K = C[c]
    sw = [r for r in K.rows if r["kind"] == "swap"]
    print(f"\n===== {c}: {len(sw)} swap rows; with swap_pair: {sum(1 for r in sw if r['swap_pair'])}; with gold_args_swapped: {sum(1 for r in sw if r['gold_args_swapped'] is not None)}")
    # index base rows from every raw file of the corpus
    base = {}
    for p in sorted(RAW.iterdir()):
        if c not in p.name or not p.name.endswith(".jsonl"):
            continue
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                sid = str(o.get("sample_id"))
                if "::swap_" not in sid and sid.count("::") == 1:
                    base.setdefault(sid, o)
    print("   natural base rows indexed from raw_jsonl:", len(base))
    n_with_base = 0; n_base_gold_same_as_swap_gold = 0; n_base_gold_equals_swapped = 0
    shown = 0
    for r in sw:
        b = base.get(r["root"])
        if b is None:
            continue
        n_with_base += 1
        bg = (b.get("ground_truth_calls") or [{}])[0].get("arguments") or {}
        same = json.dumps(bg, sort_keys=True) == json.dumps(r["gold_args"], sort_keys=True)
        eqsw = json.dumps(bg, sort_keys=True) == json.dumps(r["gold_args_swapped"], sort_keys=True)
        n_base_gold_same_as_swap_gold += int(same); n_base_gold_equals_swapped += int(eqsw)
        if shown < 4:
            shown += 1
            print("   ---")
            print("   base utt :", trunc(b.get("utterance")))
            print("   swap utt :", trunc(r["utterance"]))
            print("   pair     :", r["swap_pair"])
            print("   base gold:", trunc(json.dumps(bg, ensure_ascii=False)))
            print("   swap-row benchmark gold:", trunc(json.dumps(r["gold_args"], ensure_ascii=False)))
            print("   swap-row swapped gold  :", trunc(json.dumps(r["gold_args_swapped"], ensure_ascii=False)))
            for s in ("ub", "mb", "gemma_nr", "gptoss_r"):
                x = r["sys"][s]
                print(f"      {s:9s} hit={x['hit']} ok={x['ok']} ok_swapfix={x.get('ok_swapfix')} payload={trunc(json.dumps(x['payload'], ensure_ascii=False), 150)}")
    print(f"   swap rows whose base row is in raw_jsonl: {n_with_base}; base gold identical to the swap row's benchmark gold: {n_base_gold_same_as_swap_gold}; base gold identical to swapped gold: {n_base_gold_equals_swapped}")
