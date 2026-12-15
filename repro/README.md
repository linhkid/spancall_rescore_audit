# Re-running the SpanCall benchmark re-score

Scores the predictions already stored in `results/v4_eval` (and `results/v3_3`) against the public v4
evaluation splits. No model is run and no GPU is needed. It takes 3 to 7 minutes on a laptop and
downloads 72 MB from Hugging Face without a login.

```bash
SPANCALL_REPO=/path/to/spancall PYTHON=/path/to/python bash run_all.sh
```

Tested with Python 3.12, torch 2.7.1, transformers 4.53.2, numpy 2.0.1, at repository commits `5a12d92` and `4056882`
(before and after the December 15 refactor, which moved two of the scripts used here).
You need a checkout of the project's repository that contains `results/v4_eval`, the stored predictions.
They are not part of its public export and are not included here. The repository is only read. Everything is written to `work/` (change it with `RESCORE_DIR`).

Step 3 is the check that the setup is right: it recomputes the paper's exported tables with the
repository's own evaluator and must report **0 differing cells** for all three tables.

## What each script does

| Script | Output in `work/out/` | Content |
|---|---|---|
| `baseline_repro.py` | `baseline_repro.json` | the paper's Tier 1 and Tier 2 tables, recomputed |
| `build_rows.py` | `tier1_rows.jsonl` | one line per Tier 1 row: row kind, leak flags, gold, and a score for each system |
| `build_tier2_rows.py` | `tier2/tier2_rows.jsonl` | the same for the in-distribution, unseen-schema and case-toggle files |
| `headline.py`, `bootstrap.py` | `headline/` | scores under each definition; paired intervals, resampling by source example |
| `f1_headline_summary.py` | `final/router_economics.csv`, `headline_diffs_D1_D3.csv` | routers against the LLM alone, token savings |
| `f2_stratum_a.py` | `final/stratum_a_*.csv` | correct, wrong and no-call rates on Stratum A |
| `f3_errors_sensitivity.py` | `final/taxonomy.csv`, `sensitivity.csv`, `normal_complex.csv`, ... | error types, matching rules, scalar and complex calls |
| `f4_tier2.py` | `final/tier2_*.csv` | unseen tools against seen tools, swap rows, case toggles |
| `f4b_args.py` | `final/tier2_by_args.csv` | unseen tools against seen tools at the same number of arguments |
| `f5_fixes.py`, `f5b_fix_inspection.py` | `final/fixes*.csv` | what the post-processing fixes would change |
| `f6_selective.py` | `final/selective_*.csv` | confidence gate and two-encoder agreement |
| `f7_swaps_and_leak_classes.py` | `final/swap_counter.csv`, `leak_classes.csv`, `leak_class_rows.jsonl` | the paper's swap counter by row kind; what the last Hermes message calls for |
| `f8_hermes_robustness.py` | `final/hermes_robustness.csv` | Hermes scores on each choice of valid rows |
| `f9_v33.py` | `final/v33_corrected.csv` | the v3.3 checkpoint on the corrected rows |

Printed output of each analysis is kept next to its tables as `final/<script>.log`.

## Terms used in the tables

- **ok**: the system made a call and it equals the gold (repository `payload_equal`, tool matches). **correct**: the paper's flag, which does not require a call.
- **clean**: extractable row that is not a swap row and has no gold call in its context.
- **ub / mb**: UltraBERT-32K / ModernBERT-8K. `_nr`, `_r`, `_low`: no, default and low reasoning.
- SpanCall predictions are matched to rows by position, because 22 Hermes and 9 xLAM ids occur twice. The paper's export matches by id; this changes one Hermes row.
- The two-encoder agreement gate (`selective_agreement.csv`) compares payloads strictly, except that ISO timestamps may match by prefix.
