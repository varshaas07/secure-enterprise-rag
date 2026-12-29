"""RBAC-before-retrieval pipeline: filter candidates FIRST, then vector search.
The answerer (extractive here; LLM in production) only ever sees allowed chunks."""
import hashlib, json
from .db import init_db, get_user
from .embeddings import embed, tokens
from .rbac import can_access
from .vector_store import get_vector_store
REFUSAL="I can't find that in documents you're allowed to access."
class SecureRAG:
    def __init__(self,db_path=":memory:",threshold=0.18):
        self.db=init_db(db_path,embed=embed); self.store=get_vector_store(); self.threshold=threshold
    def query(self,username,question,top_k=3):
        user=get_user(self.db,username)
        if not user: raise ValueError(f"unknown user {username}")
        all_chunks=[dict(r) for r in self.db.execute("SELECT * FROM chunks")]
        allowed=[c for c in all_chunks if can_access(user,c)]  # filter BEFORE retrieval
        results=self.store.search(embed(question),allowed,top_k=top_k)
        qt=set(tokens(question))
        hits=[(s,c) for s,c in results if s>=self.threshold
              and len(qt & set(tokens(c["text"])))>=min(2,len(qt))]
        if hits:
            answer=hits[0][1]["text"]; outcome="allowed"; doc_ids=sorted({c["document_id"] for _,c in hits})
        else:
            answer=REFUSAL; outcome="refused"; doc_ids=[]
        self.db.execute("""INSERT INTO audit_logs(username,role,department,question,question_hash,
                           retrieved_doc_ids,outcome) VALUES(?,?,?,?,?,?,?)""",
            (username,user["role"],user["department"],question,
             hashlib.sha256(question.encode()).hexdigest(),json.dumps(doc_ids),outcome))
        self.db.commit()
        return {"answer":answer,"outcome":outcome,"doc_ids":doc_ids,
                "hits":[{"doc_id":c["document_id"],"score":round(s,3),"text":c["text"]} for s,c in hits]}
    def audit(self,limit=20):
        return [dict(r) for r in self.db.execute(
            "SELECT ts,username,role,department,question,retrieved_doc_ids,outcome FROM audit_logs ORDER BY id DESC LIMIT ?",(limit,))]
