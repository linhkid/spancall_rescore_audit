Claims "hermes" (fair_hermes_eval, stratum F, n=1277)
H1 944 rows have conversation context; in all 944 a reply_i context row contains a <tool_call> with exactly the gold tool and gold arguments, and the gold is always the FIRST call in the context. The other 333 rows have no context.
H2 structural classes of the 944 rows (last kept assistant turn = last reply_i row): (a) last reply is not a tool call, so the original assistant answered the last user turn in prose: 324 rows (34.3%); (b) last reply is a tool call different from the gold: 285 rows (30.2%); (c) last reply is the gold call: 335 rows (35.5%).
H3 class (a): commit rate ub 94.1, mb 93.2, LLMs 5.6-23.1; scored right ub 76.5, mb 71.6, LLMs 1.2-10.5.
H4 class (b): scored right ub 69.1, mb 68.8, LLMs 0.0-1.1; but the LLM answer equals the original assistant's next call on 72.3-92.3% of rows, SpanCall 0.4 / 0.7%.
H5 class (c): scored right ub 65.4, mb 43.6, LLMs 64.8-79.4 (73 of these 335 rows are swap rows).
H6 rows whose gold is valid for the last turn = rows without context and not swap (258) plus class (c) rows that are not swap rows and not a bare thank-you (225) = 483: ub 56.7, mb 41.0, LLMs 84.1-90.1.
H7 LLM no-call rate on F rows: 26.9-39.5% on rows with the gold call in context, 0.0-3.3% on the other 333 rows.
