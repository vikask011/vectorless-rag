# vectorless-rag

A RAG (Retrieval-Augmented Generation) system that works **without a vector database**. Upload a PDF, ask questions — the pipeline handles chunking, hybrid retrieval, reranking, context compression, and answer generation entirely in-process.

Built with a **FastAPI** backend and a **Next.js** frontend. Powered by [Sarvam AI](https://www.sarvam.ai/) (`sarvam-m` model).

---

## How It Works

```
PDF Upload
    │
    ▼
Text Extraction (PyMuPDF)
    │
    ▼
Chunking  ──── fixed / sentence / paragraph
    │
    ▼
HybridIndex
  ├── BM25 (rank-bm25)
  └── Embeddings (all-MiniLM-L6-v2)
    │
    ▼
Query Rewriting  ←── sarvam-m
    │
    ▼
Hybrid Retrieval  (BM25 + cosine, top-10)
    │
    ▼
Cross-Encoder Reranking  (ms-marco-MiniLM-L-6-v2, top-5)
    │
    ▼
Context Compression  ←── sarvam-m
    │
    ▼
Answer Generation (streaming SSE)  ←── sarvam-m
```

No Pinecone, Weaviate, Chroma, or FAISS — the index lives in memory per document session.

---

## Features

- **Three chunking strategies** — fixed-window (400 words, 50-word overlap), sentence-boundary, and paragraph-aware
- **Hybrid retrieval** — BM25 + dense embedding scores fused 50/50, then reranked by a cross-encoder
- **Query rewriting** — the LLM rewrites your question before retrieval to improve keyword coverage
- **Context compression** — retrieved chunks are distilled to only the sentences relevant to the query before being sent to the LLM
- **Streaming responses** — token-by-token SSE stream with a live pipeline status panel in the UI
- **Per-answer evaluation** — rate any answer 1–5 for faithfulness, completeness, and conciseness
- **Query metrics** — SQLite-backed logging of latency, token counts, BM25/embedding scores, and eval scores
- **Prompt injection detection** — common injection patterns are blocked before retrieval
- **Low-confidence flagging** — answers that admit uncertainty are highlighted in the UI

---

## Project Structure

```
vectorless-rag/
├── backend/
│   ├── main.py           # FastAPI app — upload, query, evaluate, metrics endpoints
│   ├── rag.py            # HybridIndex, chunking strategies, retrieval pipeline
│   ├── metrics.py        # SQLite query logger + summary
│   ├── requirements.txt
│   └── .env              # SARVAM_API_KEY goes here
└── frontend/
    └── app/
        └── page.tsx      # Next.js chat UI with pipeline panel and chunk inspector
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- Node.js 18+
- A [Sarvam AI](https://www.sarvam.ai/) API key

---

### Backend

```bash
cd backend
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file:

```env
SARVAM_API_KEY=your_key_here
```

Start the server:

```bash
uvicorn main:app --reload
# Runs on http://localhost:8000
```

---

### Frontend

```bash
cd frontend
npm install
npm run dev
# Runs on http://localhost:3000
```

Open [http://localhost:3000](http://localhost:3000), upload a PDF, and start asking questions.

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Check backend status and API key |
| `POST` | `/upload?strategy=fixed` | Upload a PDF and index it |
| `POST` | `/query` | Ask a question (returns SSE stream) |
| `POST` | `/evaluate` | Score an answer 1–5 |
| `GET` | `/metrics` | Aggregate query statistics |
| `GET` | `/docs` | List indexed documents |
| `DELETE` | `/doc/{doc_id}` | Remove a document from memory |

### Upload

```bash
curl -X POST "http://localhost:8000/upload?strategy=sentence" \
  -F "file=@your_document.pdf"
```

### Query (SSE)

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"doc_id": "<doc_id>", "question": "What is the termination clause?"}'
```

The stream emits three event types:

```json
{ "type": "meta",  "retrieved": [...], "rewritten_query": "...", "tokens_before_compression": 1200, "tokens_after_compression": 340 }
{ "type": "token", "text": "The termination clause..." }
{ "type": "done",  "low_confidence": false, "latency_ms": 1842.5 }
```

---

## Chunking Strategies

| Strategy | How it splits | Best for |
|----------|--------------|----------|
| `fixed` | Every 400 words with 50-word overlap | General documents |
| `sentence` | Sentence boundaries, ≤400 words per chunk | Prose-heavy text |
| `paragraph` | Paragraph breaks, ≤400 words per chunk | Structured reports |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM | Sarvam AI `sarvam-m` |
| Embeddings | `all-MiniLM-L6-v2` (sentence-transformers) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Keyword search | `rank-bm25` |
| PDF parsing | PyMuPDF (`fitz`) |
| Backend | FastAPI + uvicorn + httpx |
| Frontend | Next.js (TypeScript) |
| Metrics store | SQLite (via `metrics.py`) |

---

## Why No Vector Database?

For single-session, single-document workloads, an in-memory numpy array is fast enough and removes the operational overhead of running and maintaining a separate vector store. The entire index — BM25 corpus and embedding matrix — is built at upload time and lives in RAM for the duration of the session.

If you need persistence across restarts or multi-user concurrent sessions, swap `HybridIndex` for a proper vector store.



