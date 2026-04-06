import fitz, re, numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sentence_transformers.cross_encoder import CrossEncoder

CHUNK_SIZE    = 400
CHUNK_OVERLAP = 50
TOP_K         = 10
FINAL_K       = 5

_embedder = SentenceTransformer("all-MiniLM-L6-v2")
_reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


# ── Chunking strategies ──────────────────────────────────────────────────────

def chunk_fixed(text: str) -> list[str]:
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i: i + CHUNK_SIZE]))
        i += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks

def chunk_sentence(text: str) -> list[str]:
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks, buf, count = [], [], 0
    for s in sentences:
        words = len(s.split())
        if count + words > CHUNK_SIZE and buf:
            chunks.append(" ".join(buf))
            buf = buf[-3:]
            count = sum(len(x.split()) for x in buf)
        buf.append(s)
        count += words
    if buf:
        chunks.append(" ".join(buf))
    return chunks

def chunk_paragraph(text: str) -> list[str]:
    paras = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    chunks, buf, count = [], [], 0
    for p in paras:
        words = len(p.split())
        if count + words > CHUNK_SIZE and buf:
            chunks.append("\n\n".join(buf))
            buf = []
            count = 0
        buf.append(p)
        count += words
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks

CHUNK_FNS = {"fixed": chunk_fixed, "sentence": chunk_sentence, "paragraph": chunk_paragraph}


# ── Index ────────────────────────────────────────────────────────────────────

def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())

def cosine(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


class HybridIndex:
    def __init__(self):
        self.chunks: list[str] = []
        self.bm25 = None
        self.embeddings = None

    def build(self, chunks: list[str]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c) for c in chunks])
        self.embeddings = _embedder.encode(chunks, show_progress_bar=False)

    def retrieve(self, query: str, top_k: int = TOP_K, final_k: int = FINAL_K):
        bm25_scores = np.array(self.bm25.get_scores(tokenize(query)))
        bm25_norm   = bm25_scores / (bm25_scores.max() + 1e-9)

        q_emb      = _embedder.encode([query], show_progress_bar=False)[0]
        emb_scores = np.array([cosine(q_emb, e) for e in self.embeddings])
        emb_norm   = (emb_scores - emb_scores.min()) / (emb_scores.max() - emb_scores.min() + 1e-9)

        fusion      = 0.5 * bm25_norm + 0.5 * emb_norm
        top_indices = np.argsort(fusion)[::-1][:top_k].tolist()

        pairs     = [(query, self.chunks[i]) for i in top_indices]
        ce_scores = _reranker.predict(pairs)
        ranked    = sorted(zip(top_indices, ce_scores), key=lambda x: x[1], reverse=True)[:final_k]

        results = []
        for rank, (i, ce_score) in enumerate(ranked):
            results.append({
                "chunk_id":    int(i),
                "text":        self.chunks[i],
                "bm25_score":  round(float(bm25_scores[i]), 4),
                "embed_score": round(float(emb_scores[i]),  4),
                "score":       round(float(ce_score),       4),
                "preview":     " ".join(self.chunks[i].split()[:20]) + "…",
            })
        return results


indexes: dict[str, HybridIndex] = {}


def extract_text(pdf_bytes: bytes) -> str:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    return "\n".join(page.get_text() for page in doc)


def ingest_pdf(doc_id: str, pdf_bytes: bytes, strategy: str = "fixed"):
    text   = extract_text(pdf_bytes)
    chunks = CHUNK_FNS.get(strategy, chunk_fixed)(text)
    idx    = HybridIndex()
    idx.build(chunks)
    indexes[doc_id] = idx
    return len(chunks)


def get_context_with_meta(doc_id: str, query: str):
    if doc_id not in indexes:
        raise ValueError("Document not found")
    results = indexes[doc_id].retrieve(query)
    context = "\n\n---\n\n".join(r["text"] for r in results)
    return context, results