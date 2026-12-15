Claims "core" (stratum F of fair_hermes_eval n=1277 and fair_xlam_eval n=1277; percent; SpanCall uses the prediction on the same row)
C1 official exact: ub 68.7 / 76.6, mb 60.1 / 79.1 (Hermes / xLAM). Committed-only exact: ub 65.2 / 72.2 (macro 68.7), mb 56.3 / 75.2 (macro 65.7). LLMs unchanged by committing: Hermes 38.1-42.7, xLAM 74.5-79.7, macro 58.4-60.7.
C2 clean F rows (no swap row, no gold call in context): Hermes n=258, xLAM n=1056. Committed-only: ub 53.5 / 71.9, mb 45.7 / 75.1; LLMs 85.3-88.8 / 86.4-92.2.
C3 differences SpanCall minus LLM on clean rows: macro ub -27.8..-24.1 pp, mb -30.0..-26.4 pp; every one of the 12 per-corpus-per-LLM 95% cluster-bootstrap intervals per backbone lies below 0.
C4 Router (SpanCall if it committed, else LLM) minus LLM on clean rows: macro ub -16.3..-13.3, mb -18.4..-15.3 pp.
C5 Router+Schema (LLM if SpanCall did not commit or its predicted tool has array/object parameters) minus LLM on clean rows: Hermes ub -12.0..-9.7, mb -15.9..-13.2; xLAM ub -1.0..+3.0, mb +1.2..+5.4; macro ub -6.5..-4.2, mb -7.3..-4.7 pp. On xLAM with mb: interval above 0 for 4 of 6 LLMs, none below 0.
C6 Router+Schema on clean rows: share of rows answered by the LLM 42-44% (Hermes), 26% (xLAM); token saving 55-59% (Hermes), 70-75% (xLAM).
C7 Same comparison on the uncorrected benchmark (all F rows, committed-only): Router+Schema minus LLM macro +20.9..+22.7 (ub), +19.6..+21.3 (mb) pp.
C8 clean rows by complexity (normal = all-scalar gold): Hermes normal n=175 ub 64.0 mb 56.0 LLM 92.0-95.4; complex n=83 ub 31.3 mb 24.1 LLM 66.3-77.1. xLAM normal n=892 ub 80.7 mb 83.6 LLM 86.7-93.0; complex n=164 ub 23.8 mb 28.7 LLM 84.8-87.8.
