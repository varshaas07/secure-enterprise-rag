# Secure Enterprise RAG — Production Upgrade (local, not pushed)

Simple words: same secure chatbot idea, now with a real database, finer roles
(employee < manager < admin), a diary of every question (audit log), and tests
that run through the actual search pipeline — not a copy of it.

## What changed vs v1
1. **DB layer** (`app/db.py`) — SQLite locally; tables `roles, users, documents,
   chunks (department, min_role_level, metadata, embedding), audit_logs`.
   Seeded users: hr_employee, hr_manager, finance_employee, finance_manager, admin.
2. **Finer roles** (`app/rbac.py`) — department isolation AND level: an HR
   employee cannot see HR manager-only salary bands; HR manager can; admin sees all.
3. **RBAC-before-retrieval** (`app/pipeline.py`) — candidates filtered by
   role+department+level BEFORE vector search; answerer only sees allowed chunks.
   Prompt-injection wording cannot widen the candidate set.
4. **Audit logs** — every query logs user, role, department, question + SHA-256
   hash, retrieved doc ids, allowed/refused, timestamp. Query via `demo.py --audit`.
5. **Vector store abstraction** (`app/vector_store.py`) — local SQLite/pure-Python
   cosine (FAISS not installed here); pgvector/Qdrant swap documented in
   `docs/PRODUCTION_DB.md`, config only, not live-hosted.
6. **Real pipeline evals** (`evals/run_evals.py`) — 70 tasks through the actual
   DB+RBAC+vector pipeline, extractive answer (no LLM key).

## Measured (29 Dec 2026, local)
- Tests: **10/10 pass** (`python3 -m unittest discover tests`)
- Evals: **70 tasks** (20 HR, 20 Finance, 10 leakage, 10 unanswerable, 10 manager)
  - Retrieval hit@3: **100%** (45 answerable)
  - Refusal rate: **100%** (25 should-refuse)
  - Leakage (forbidden doc retrieved): **0/15** leakage+manager-blocked attempts
  - Audit rows created: 70/70 queries

## Run
```bash
python3 demo.py                                  # scripted demo as 4 users
python3 demo.py --user hr_manager --query "confidential salary bands"
python3 demo.py --list-users
python3 demo.py --audit
python3 -m unittest discover tests
python3 evals/run_evals.py
```
No dependencies beyond Python 3 stdlib.

## Honest limits
- Synthetic 13-document corpus; 100% numbers validate the security boundary and
  harness, not real-company answer quality.
- Embeddings are offline hashing vectors, not Gemini embeddings; swap via same
  `embed()` interface. LLM generation not tested (no API key) — extractive answer.
- SQLite local; Postgres/pgvector/Qdrant is documented config, not live-hosted.
- Original Streamlit/Supabase app not modified or executed in this upgrade folder;
  integration = point app login at `users` table and query path at `SecureRAG`.

## Interview lines
- "RBAC is enforced before retrieval, so the LLM never sees unauthorised chunks —
  prompt injection can't widen the candidate set."
- "Roles are department plus level: employee, manager, admin. I tested
  cross-department, manager-only, and injection attempts: 0/15 leaked."
- "Every query is audit-logged with user, role, retrieved docs and outcome."
