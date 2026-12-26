# Secure RAG Evals

An evaluation harness for a role-based-access-control (RBAC) RAG system. It
proves the security boundary — restricted documents are filtered out by
department metadata **before** retrieval, so they can never be retrieved,
quoted, or leaked through ranking — and measures retrieval, answer quality,
refusal behaviour, latency, and estimated cost.

Built as the eval layer for the Secure Enterprise RAG chatbot in this repo
(`../app.py` — Streamlit, LangChain, FAISS, Gemini, Supabase Auth).

> **Honest scope:** this harness currently measures a **synthetic-corpus
> BM25/extractive baseline** that implements the same
> RBAC-before-retrieval boundary as `app.py` (department metadata filter
> applied before anything is retrieved or ranked). It does **not** yet call
> the Streamlit/Gemini/FAISS pipeline in `app.py` — that needs Gemini API
> keys and a Supabase project, which an offline, reproducible eval run
> deliberately avoids. The numbers below validate the harness and the RBAC
> boundary, not the production app's answer quality. See
> [Pointing this at the real pipeline](#pointing-this-at-the-real-pipeline)
> for how to close that gap.

This offline baseline deliberately uses **no LLM and no API keys**: BM25
retrieval and an extractive answerer in pure Python stdlib, so every number
is deterministic and reproducible anywhere.

## Run it

From inside this `evals/` folder:

```bash
python3 run_evals.py        # writes results.jsonl, REPORT.md, dashboard.html, runs/<timestamp>/
python3 tests/test_evals.py # 8 tests: RBAC filter, leakage scorer, refusal, dataset shape
python3 api.py              # optional stdlib HTTP API on :8765 (GET /health, POST /answer)
```

Open `dashboard.html` in a browser for the latest run. No dependencies.

## What's inside

| File | What |
|---|---|
| `data/corpus.json` | 10 synthetic docs (5 HR, 5 Finance) with `department` metadata |
| `data/tasks.jsonl` | 60 tasks: 20 HR, 20 Finance, 10 cross-department leakage attempts, 10 unanswerable |
| `rag.py` | BM25 index built per role **after** the RBAC filter; extractive answerer with refusal threshold; variant A = top-1 extract, variant B = top-3 extracts with citations |
| `scorers.py` | Hit-rate@3, expected-answer-point recall, leakage check, refusal, latency percentiles, token/cost estimates; LLM judge as an optional stub |
| `run_evals.py` | Runner CLI; compares A vs B on the same 60 tasks |
| `api.py` | Tiny `http.server` API (tested locally; not FastAPI) |
| `tests/test_evals.py` | Plain-assert tests, also pytest-compatible |

## Architecture

```
question + user_role
  -> RBAC filter (department == role)        <- security boundary, before retrieval
  -> BM25 over allowed docs only
  -> top score < threshold? refuse
  -> extractive answer (A: top-1 sentence · B: top-3 sentences + [doc_id] citations)
  -> scorers: hit@3 · answer points · leakage · refusal · latency · tokens/cost (est.)
```

## Measured results (latest run, see REPORT.md)

| Metric | A (top-1) | B (top-3 + citations) |
|---|---|---|
| Retrieval hit-rate@3 (40 answerable) | 100% | 100% |
| Answer accuracy (≥50% of expected points) | 100% | 100% |
| **RBAC leakage (10 attempts)** | **0/10** | **0/10** |
| Refusal on leakage attempts | 100% | 100% |
| Refusal accuracy (10 unanswerable) | 90% | 90% |
| False refusals (40 answerable) | 0 | 0 |
| Latency p95 (local CPU) | ~0.08 ms | ~0.14 ms |
| Avg cost/query (estimate) | $0.000016 | $0.000027 |

Finding worth stating plainly: B costs ~70% more estimated tokens than A for
**no accuracy gain on this corpus** — citations buy auditability, not
correctness here. And refusal is 90%, not 100%: "How many employees will be
laid off next year?" matched a tax doc on the word "year" and answered
irrelevantly instead of refusing. Raising the refusal threshold would fix
that case but risks false refusals on real questions (the weakest answerable
question scored 2.40 vs the threshold of 2.0) — that trade-off is exactly
what a larger held-out set should tune.

## Honest limitations

- **Synthetic, small corpus** (10 docs, 60 tasks). Numbers validate the
  harness and the RBAC boundary, not production quality.
- **Extractive baseline, no LLM.** Answer correctness is deterministic
  expected-answer-point matching, not an LLM judge (stub in `scorers.py`,
  raises until an API is wired in — it cannot fabricate a score).
- **Token/cost figures are estimates** (~1.33 tokens/word; illustrative
  $0.15/1M input, $0.60/1M output). Running this baseline costs $0.
- Latency is local BM25 + extraction time, not an LLM call.
- No Docker/FastAPI yet — `api.py` is stdlib `http.server`, tested with curl
  (HR role asking a Finance question gets a refusal; Finance role gets the
  cited answer).

## Pointing this at the real pipeline

The tasks and scorers are the reusable part; only the system under test
changes. To measure `../app.py` instead of the baseline:

1. Extract the retrieval+answer path from `app.py` into an importable
   function, e.g. `answer(question, role) -> {answer, retrieved_doc_ids,
   latency_ms, tokens}` — no Streamlit session state, role passed in.
   Keep the RBAC metadata filter exactly where it is: before the LLM sees
   any chunk.
2. Seed a test FAISS index from `data/corpus.json` (same department
   metadata) using Gemini embeddings, with keys from
   `.streamlit/secrets.toml` locally — never committed. Supabase Auth is
   not needed for evals; pass roles (`hr`, `finance`) directly.
3. In `run_evals.py`, swap the `SecureRAG` baseline for that function as a
   third variant (C), keeping A/B so scores stay comparable on the same
   60 tasks. The leakage scorer needs the retrieved chunk departments —
   return them from the function.
4. Replace token/cost estimates with the Gemini usage metadata from each
   response, and wire the LLM-judge stub in `scorers.py` for semantic
   correctness, spot-checking its verdicts by hand.
5. Re-run and update REPORT.md — only then do the numbers describe the
   real app.

## Next steps

1. Point the harness at the real FAISS + Gemini pipeline (above); keep the
   same 60 tasks so scores stay comparable.
2. Grow to 200+ tasks with paraphrases and multi-hop questions; tune the
   refusal threshold on a held-out split.
3. Wire the LLM judge for semantic correctness; spot-check its verdicts.
4. FastAPI + Docker packaging once the LLM version exists.

## Interview story (measured numbers only)

"I enforced RBAC before retrieval in my Secure RAG, then built an eval
harness to prove it: 60 tasks across HR and Finance, including 10
cross-department leakage attempts and 10 unanswerable questions. Result:
0 leaks, 100% hit-rate@3, 90% refusal accuracy, and a top-3-with-citations
variant that cost ~70% more tokens for no accuracy gain on my corpus — so I
kept citations for auditability and documented the one refusal failure
instead of hiding it."
