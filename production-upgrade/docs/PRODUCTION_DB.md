# Production DB design (config only, not live-hosted)
Local runs on SQLite. Production swap, same schema:
- Postgres: roles/users/documents/chunks/audit_logs tables as-is; chunks.embedding
  TEXT(JSON) -> `vector(512)` with pgvector, HNSW index; filter
  `WHERE (department=$dept OR department='general') AND min_role_level<=$level`
  BEFORE `ORDER BY embedding <=> $query LIMIT 3` (RBAC-before-retrieval in SQL).
- Or Qdrant: collection with payload {department,min_role_level,document_id},
  payload filter applied in search request.
- Set VECTOR_STORE=pgvector|qdrant + DATABASE_URL in secrets; implement
  VectorStore.search() for that backend. No live server is created by this repo.
- Embeddings: replace hashing embed() with Gemini/OpenAI embeddings, same interface.
- Auth: keep Supabase Auth; map auth user -> users.username/role in DB.
