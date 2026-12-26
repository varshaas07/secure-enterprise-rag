# Secure Enterprise RAG — Multimodal PDF Chatbot with RBAC

A Streamlit chatbot that answers questions over PDFs containing text, tables,
and figures/charts — with role-based access control enforced as a hard filter
at the retrieval layer, not as a prompt instruction. The LLM never sees a
chunk the logged-in user's role isn't cleared for.

## How it works

1. **Login** — Supabase Auth (email + password); each employee's role
   (`general`, `finance`, `hr`, `marketing`, `exec`) is read from a
   `profiles` table.
2. **Multimodal extraction** — pdfplumber extracts text (with table regions
   excluded so table cells don't leak into the text stream) and tables as
   markdown; PyMuPDF renders pages with visuals, and a Gemini vision model
   describes charts/diagrams so they're searchable too.
3. **Content-based department tagging** — each paragraph is classified by
   what it actually talks about (keyword scoring, optional LLM fallback for
   ambiguous text), so one document spanning multiple departments is split
   correctly regardless of who uploaded it.
4. **Indexing** — chunks are embedded with Gemini embeddings and stored in
   FAISS with `department` and `access_level` metadata.
5. **RBAC retrieval** — search results are filtered by the user's role
   permissions before anything reaches the LLM. `exec`-tier chunks are only
   visible to the exec role.

## Tech stack

Python · Streamlit · LangChain · FAISS · Gemini (chat, vision, embeddings) ·
Supabase Auth · PyMuPDF · pdfplumber

## Run locally

```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# fill in your own keys in .streamlit/secrets.toml
streamlit run app.py
```

You also need a Supabase project with Auth users created and a `profiles`
table mapping each user to a role. Never commit `.streamlit/secrets.toml`
or a Supabase service-role key — this app only needs the anon/publishable key.

## Evaluation

[`evals/`](evals/) contains an evaluation harness for the RBAC boundary:
60 tasks (20 HR, 20 Finance, 10 cross-department leakage attempts,
10 unanswerable questions) scored for retrieval hit-rate, answer accuracy,
leakage, refusal behaviour, latency, and estimated cost.

Headline measured results (see [`evals/REPORT.md`](evals/REPORT.md) and
[`evals/dashboard.html`](evals/dashboard.html)):

- **RBAC leakage: 0/10** cross-department attempts leaked
- Retrieval hit-rate@3 and answer accuracy: 100% (40 answerable tasks)
- Refusal accuracy on unanswerable questions: 90%
- A top-3-with-citations variant cost ~70% more estimated tokens than
  top-1 for no accuracy gain on this corpus — citations buy auditability

Honest caveat: the harness currently measures a synthetic-corpus
BM25/extractive baseline implementing the same RBAC-before-retrieval
boundary as this app; it does not yet call the Streamlit/Gemini/FAISS
pipeline above (that needs API keys and Supabase). It validates the harness
and the security boundary, not production answer quality.
[`evals/README.md`](evals/README.md) documents how to point it at the real
pipeline.

```bash
cd evals
python3 run_evals.py        # reproduce REPORT.md + dashboard.html
python3 tests/test_evals.py # 8 tests, no dependencies
```
