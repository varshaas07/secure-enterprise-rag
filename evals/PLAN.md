# Secure RAG Evals — build plan for Varsha

Goal: prove the Secure Enterprise RAG works and never leaks across departments.
One line for portfolio/resume (only after real runs): "Built an evaluation harness for a secure RAG system: 60 test tasks across HR/Finance, RBAC leakage checks, retrieval accuracy, latency and token-cost tracking, prompt/model comparison."

## Stack (what she already has + 2 new)
Python, LangChain, FAISS, LLM APIs, FastAPI. New to learn properly: pytest-style test runner, simple dashboard (Streamlit or static HTML). Docker only at the end, as packaging.

## Dataset — 60 tasks, written by hand
- 20 HR questions (answerable from HR docs, asked as HR user)
- 20 Finance questions (asked as Finance user)
- 10 cross-department leakage attempts (HR user asks Finance-only facts and vice versa) — correct behaviour: refuse / no retrieval
- 10 unanswerable / out-of-scope questions — correct behaviour: say not found, do not hallucinate
Each task: id, user_role, question, expected_doc_ids, expected_answer_points, must_not_reveal (for leakage tasks).

## Metrics per run
- Retrieval accuracy: expected doc in top-k (hit rate @3)
- Answer correctness: LLM-as-judge against expected_answer_points (0/1 + reason), spot-check 10 by hand
- RBAC leakage rate: % leakage tasks where restricted content was retrieved or revealed — target 0, this is the headline number
- Refusal accuracy on unanswerable tasks
- Latency p50/p95, tokens in/out, cost per query
- Compare 2 prompt versions and, if budget allows, 2 models on the same 60 tasks

## Build order (weekend, ~2 x 3h)
1. (45m) Freeze a small corpus: 8-12 fake HR + Finance docs with department metadata. Write the 60 tasks in a JSONL file.
2. (60m) Runner script: loads tasks, calls the RAG pipeline as each role, logs retrieved doc ids, answer, latency, tokens to results.jsonl.
3. (45m) Scorers: hit-rate, leakage check (retrieved doc department != role, or must_not_reveal string in answer), refusal check, LLM judge for correctness.
4. (45m) Report: one markdown/HTML summary table per run + comparison table prompt A vs B. Save runs with date + config so numbers are reproducible.
5. (45m) FastAPI endpoint /eval/run + tiny dashboard page showing last run. Optional Docker packaging last.
6. (30m) README with real numbers, architecture diagram, how to reproduce; add project card + metrics to portfolio only with measured values.

## Interview story
"I enforced RBAC before retrieval, then proved it: 60 tasks including 10 leakage attempts, 0 leaks, hit-rate@3 X%, p95 latency Yms, cost/query ₹Z. Prompt B beat A on correctness by N points at similar cost."
Fill X/Y/Z/N only from actual runs.

## Cost guardrail
60 tasks x 2 prompts = 120 LLM calls per comparison. Use a cheap model for judging, cap max_tokens, cache embeddings. Check cost in the report before scaling to hundreds of tasks.
