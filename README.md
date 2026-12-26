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
