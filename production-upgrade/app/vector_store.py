"""Vector-store abstraction.
Local: SQLiteVectorStore (vectors in chunks.embedding, pure-Python cosine; FAISS
not installed in this env, interface identical). Production: set VECTOR_STORE=
pgvector|qdrant and implement same search() against that service -- config only
here, NOT live-hosted. See docs/PRODUCTION_DB.md."""
import json, os
from .embeddings import cosine
class VectorStore:
    def search(self,query_vec,candidate_chunks,top_k=3): raise NotImplementedError
class SQLiteVectorStore(VectorStore):
    def search(self,query_vec,candidate_chunks,top_k=3):
        scored=[(cosine(query_vec,json.loads(ch["embedding"])),ch) for ch in candidate_chunks]
        return sorted(scored,key=lambda x:-x[0])[:top_k]
def get_vector_store():
    kind=os.environ.get("VECTOR_STORE","sqlite")
    if kind=="sqlite": return SQLiteVectorStore()
    raise RuntimeError(f"VECTOR_STORE={kind} is config-documented only; no live {kind} configured")
