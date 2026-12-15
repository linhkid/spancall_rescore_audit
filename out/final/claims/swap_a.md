Claims "swap_a"
S1 swap rows in Tier 1 stratum F: 148 (Hermes), 221 (xLAM). For every swap row whose base row (id without the ::swap_ suffix) is in the same raw_jsonl file, the gold arguments are identical to the base row's gold and never equal to the base gold with the two values exchanged, while the utterance differs.
S2 committed-only exact on xLAM swap rows against benchmark gold: ub 73.8, mb 75.6, LLMs 16.3-21.7; against the gold with the two values exchanged: ub 4.1, mb 6.8, LLMs 55.2-68.8.
S3 the paper's swap counter (keys equal, tool right, payload not equal, sorted lower-cased value strings equal, order different) is reproduced exactly; of the six LLMs' counts, 344 of 349 (98.6%) on Hermes and 757 of 758 (99.9%) on xLAM fall on swap rows. SpanCall: 0 / 0 on Hermes, 10 (ub) / 12 (mb) on xLAM.
A1 every one of the 916 Tier 1 stratum-A rows has exactly one gold call to an offered tool.
A2 outcomes on stratum A (458 rows per corpus), correct / wrong / no call: Hermes ub 17/48/34, mb 15/50/35, LLMs correct 32-34, wrong 49-59; xLAM ub 14/52/34, mb 15/54/31, LLMs correct 58-60, wrong 38-39.
A3 wrong-call rate SpanCall minus LLM: xLAM +13.1..+14.6 (ub), +15.3..+16.8 (mb) pp, all 12 intervals above 0; Hermes -10.9..+1.3 pp, interval below 0 for 2 of 6 (ub) and 1 of 6 (mb).
A4 the 171 A_adv rows per corpus contain one injected U+200B or U+FFFD character (in the utterance or a context row); SpanCall answers 42 / 33% (Hermes ub / mb) and 33 / 32% (xLAM) of them exactly right, the LLMs 36-38% and 73-78%.
