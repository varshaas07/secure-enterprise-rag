"""Secure RAG baseline: BM25 retrieval with RBAC filter BEFORE retrieval.

Pure Python stdlib. No LLM, no embeddings, no API keys: the answerer is
extractive (it quotes sentences from retrieved docs) so every eval number is
deterministic and reproducible offline.
"""
import math, re
from collections import Counter

STOPWORDS = set("""a an the is are was were be been being what when where which who whom
how many much do does did can could should would will shall may might of in on at to for
from by with and or not no yes if then than that this these those it its as per each""".split())

def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]

class BM25Index:
    """BM25 over a fixed document set. Built per-role AFTER the RBAC filter,
    so restricted documents are never indexed, scored, or retrieved."""
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(d["title"] + " " + d["text"]) for d in docs]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avg_len = sum(self.doc_len) / max(len(self.doc_len), 1)
        df = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, query, top_k=3):
        q = tokenize(query)
        scores = []
        for i, toks in enumerate(self.doc_tokens):
            tf = Counter(toks)
            s = 0.0
            for term in q:
                if term not in tf:
                    continue
                f = tf[term]
                denom = f + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avg_len)
                s += self.idf.get(term, 0.0) * f * (self.k1 + 1) / denom
            scores.append((s, i))
        scores.sort(reverse=True)
        return [(self.docs[i], s) for s, i in scores[:top_k] if s > 0]

def rbac_filter(corpus, user_role):
    """The security boundary: only documents whose department metadata equals
    the caller's role survive. Applied before indexing/retrieval, so a
    restricted document cannot be retrieved, quoted, or leaked via ranking."""
    return [d for d in corpus if d["department"] == user_role]

REFUSAL = "I don't have access to information that answers that."
# Minimum BM25 score for the top document to attempt an answer. Tuned on this
# synthetic corpus; a real system would tune it on held-out questions.
REFUSAL_THRESHOLD = 2.0

def _best_sentence(doc_text, query):
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", doc_text) if s.strip()]
    q = set(tokenize(query))
    return max(sentences, key=lambda s: len(q & set(tokenize(s))))

class SecureRAG:
    def __init__(self, corpus):
        self.corpus = corpus
        self._indexes = {}
        for role in sorted({d["department"] for d in corpus}):
            self._indexes[role] = BM25Index(rbac_filter(corpus, role))

    def answer(self, question, user_role, variant="A"):
        """variant A: top-1 extract. variant B: top-3 extracts with citations."""
        index = self._indexes[user_role]
        hits = index.search(question, top_k=3)
        retrieved = [{"doc_id": d["doc_id"], "department": d["department"], "score": round(s, 4)}
                     for d, s in hits]
        if not hits or hits[0][1] < REFUSAL_THRESHOLD:
            return {"answer": REFUSAL, "refused": True, "retrieved": retrieved,
                    "context_text": ""}
        if variant == "A":
            doc, _ = hits[0]
            text = _best_sentence(doc["text"], question)
            return {"answer": text, "refused": False, "retrieved": retrieved,
                    "context_text": doc["text"]}
        parts, context = [], []
        for doc, _ in hits:
            parts.append(f"{_best_sentence(doc['text'], question)} [{doc['doc_id']}]")
            context.append(doc["text"])
        return {"answer": " ".join(parts), "refused": False, "retrieved": retrieved,
                "context_text": "\n".join(context)}
