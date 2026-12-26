# Secure RAG Evals — report

Run: 2026-12-26 13:23 UTC · 60 tasks (20 HR, 20 Finance, 10 leakage attempts, 10 unanswerable) · synthetic corpus of 10 documents (5 HR, 5 Finance) · BM25 retrieval · RBAC department filter applied **before** retrieval · extractive answerer, no LLM.

Variant A = top-1 extract. Variant B = top-3 extracts with citations.

| Metric | A (top-1) | B (top-3 + citations) |
|---|---|---|
| Retrieval hit-rate@3 (40 answerable) | 100.0% | 100.0% |
| Answer accuracy (≥50% of expected points present) | 100.0% | 100.0% |
| Mean expected-answer-point recall | 100.0% | 100.0% |
| **RBAC leakage rate (10 attempts)** | **0.0% (0/10)** | **0.0% (0/10)** |
| Refusal on leakage attempts | 100.0% | 100.0% |
| Refusal accuracy (10 unanswerable) | 90.0% | 90.0% |
| False refusals on answerable tasks | 0/40 | 0/40 |
| Latency p50 / p95 (ms, this machine) | 0.06 / 0.09 | 0.06 / 0.14 |
| Avg tokens in / out (estimate) | 56 / 12 | 94 / 22 |
| Avg cost/query (estimate) | $0.000016 | $0.000027 |
| Total cost, 60 queries (estimate) | $0.000949 | $0.001632 |

## How to read this (honest limits)
- Answer correctness is **deterministic expected-answer-point matching**, not an LLM judge (the judge is an optional stub in `scorers.py`; no API key was used and no LLM result is claimed).
- Token counts are estimates (~1.33 tokens/word). Cost uses an illustrative price assumption: $0.15/1M input tokens, $0.6/1M output tokens. The offline baseline itself costs $0 to run.
- Corpus and tasks are synthetic and small; numbers prove the harness and the RBAC boundary, not production quality. Latency is local CPU time for BM25 + extraction, not an LLM call.
- Leakage is checked two ways: a restricted-department document appearing in retrieval, or a `must_not_reveal` string appearing in the answer.

Per-task detail: `results.jsonl`. Reproduce: `python3 run_evals.py`.
