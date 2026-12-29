"""Offline deterministic hashing embeddings (TF, 512-d). Swap with Gemini/OpenAI
embeddings in production via same embed(text)->list[float] interface."""
import hashlib, math, re
STOP=set("the a an is are of to in for per each what how many much does do can i me my".split())
def tokens(t): return [w for w in re.findall(r"[a-z0-9]+",t.lower()) if w not in STOP]
def embed(text,dim=512):
    v=[0.0]*dim
    for w in tokens(text):
        h=int(hashlib.md5(w.encode()).hexdigest(),16); v[h%dim]+=1.0
    n=math.sqrt(sum(x*x for x in v)) or 1.0
    return [x/n for x in v]
def cosine(a,b): return sum(x*y for x,y in zip(a,b))
