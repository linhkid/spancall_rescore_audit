#!/usr/bin/env bash
# Re-run the whole re-score from the public evaluation splits and the predictions stored in the repository.
#   SPANCALL_REPO=/path/to/spancall PYTHON=/path/to/python bash run_all.sh
# Needs: numpy, pyarrow, huggingface_hub, jinja2, PyYAML, torch, transformers (the repository imports the last two). No GPU, no model is run.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export SPANCALL_REPO="${SPANCALL_REPO:-$here/../../spancall}"
export RESCORE_DIR="${RESCORE_DIR:-$here/work}"
PY="${PYTHON:-python3} -B"
if [ ! -d "$SPANCALL_REPO/results/v4_eval" ]; then
  echo "Set SPANCALL_REPO to a checkout of the spancall repository that contains results/v4_eval (looked in: $SPANCALL_REPO)"; exit 1
fi
W="$RESCORE_DIR"; mkdir -p "$W/raw_jsonl" "$W/eval_v4" "$W/out/tier2" "$W/out/headline" "$W/out/final"
cd "$here"
if [ ! -f "$W/data_hf/v4/xlam_test_adversarial-00000-of-00001.parquet" ]; then
  echo "== 1/6 download the eight v4 evaluation splits (72 MB)"; $PY hf_download_eval.py convoicon/spancall "$W/data_hf"
fi
echo "== 2/6 rebuild the benchmark with the repository's own builder"
$PY convert_to_raw_jsonl.py "$SPANCALL_REPO" "$W/data_hf/v4" "$W/raw_jsonl"
builder="$SPANCALL_REPO/scripts/data/build_fair_eval_v4.py"   # where it lives since the Dec 15 refactor
[ -f "$builder" ] || builder="$SPANCALL_REPO/scripts/build_fair_eval_v4.py"
$PY "$builder" --data-dir "$W/raw_jsonl" --out-dir "$W/eval_v4" --seed 42 --adv-limit 0 --quiet
echo "== 3/6 reproduce the paper's tables (expect 0 differing cells)"
$PY baseline_repro.py "$SPANCALL_REPO" "$W/eval_v4" "$W/out"
echo "== 4/6 per-row tables"
$PY build_rows.py; $PY build_tier2_rows.py
echo "== 5/6 headline and bootstrap (a few minutes)"
$PY headline.py > "$W/out/headline/log.txt"; $PY bootstrap.py >> "$W/out/headline/log.txt"
echo "== 6/6 analyses (printed output is kept in out/final/*.log)"
for s in f1_headline_summary f2_stratum_a f3_errors_sensitivity f4_tier2 f4b_args f5_fixes f5b_fix_inspection f6_selective f7_swaps_and_leak_classes f8_hermes_robustness f9_v33; do
  echo "   $s"; $PY "$s.py" > "$W/out/final/$s.log"
done
echo "done: tables in $W/out/final and $W/out/headline"
