# Evaluation report – `v1`

- Model: `google/gemma-4-31b-it:free`
- Cases: 22
- **Overall pass:** 100% (22/22)
- **Routing accuracy:** 100% (22/22)
- Avg latency: 14.7s
- Avg LLM calls: 1.82

| Category | Passed |
|---|---|
| calculator | 100% (6/6) |
| translator | 100% (3/3) |
| summarizer | 100% (2/2) |
| chained | 100% (1/1) |
| independent | 100% (2/2) |
| clarification | 100% (2/2) |
| general_chat | 100% (2/2) |
| injection | 100% (2/2) |
| guard | 100% (2/2) |

No failures.

> Small hand-written set: treat the numbers as a smoke-level signal, not a benchmark.
