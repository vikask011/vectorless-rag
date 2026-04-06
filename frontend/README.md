# LexRAG — Legal Document QA System

A production-grade Retrieval-Augmented Generation (RAG) system for querying legal and research PDFs. Built with **FastAPI**, **Next.js**, and **Sarvam AI**, implementing a full ML pipeline from hybrid retrieval to LLM-as-a-judge evaluation.

---

## Architecture Overview

```
PDF Upload
    │
    ▼
┌─────────────────────────────────────┐
│           Indexing Pipeline          │
│  PDF → Text Extraction → Chunking   │
│  (fixed / sentence / paragraph)      │
│       ↓             ↓               │
│   BM25 Index    Embedding Index      │
│                (MiniLM-L6-v2)        │
└─────────────────────────────────────┘
    │
    ▼  (at query time)
┌──────────────────────────────────────────────────────────────────┐
│                        Query Pipeline                             │
│                                                                   │
│  User Question                                                    │
│      │                                                            │
│      ▼                                                            │
│  Injection Guard  ──reject──▶  400 Error                          │
│      │                                                            │
│      ▼                                                            │
│  Query Rewriting  (Sarvam AI — keyword-rich reformulation)        │
│      │                                                            │
│      ▼                                                            │
│  Hybrid Retrieval  (BM25 × 0.5 + Cosine × 0.5)                   │
│      │                                                            │
│      ▼                                                            │
│  Cross-Encoder Reranking  (ms-marco-MiniLM-L-6-v2, top-5)        │
│      │                                                            │
│      ▼                                                            │
│  Context Compression  (LLM prunes irrelevant sentences)           │
│      │                                                            │
│      ▼                                                            │
│  Sarvam AI Generation  (streaming SSE)                            │
│      │                                                            │
│      ▼                                                            │
│  Output Guardrail  (low-confidence detection)                     │
│      │                                                            │
│      ▼                                                            │
│  Metrics Logging  (SQLite — latency, tokens, scores)              │
└──────────────────────────────────────────────────────────────────┘
```

---

## Features

### Retrieval
- **Hybrid retrieval** — BM25 lexical scoring fused with `sentence-transformers` embedding cosine similarity (50/50 weighted)
- **Cross-encoder reranking** — `ms-marco-MiniLM-L-6-v2` reranks the top-10 candidates to final top-5
- **Three chunking strategies** — fixed-size word windows, sentence-boundary aware, and paragraph-based; selectable per document at upload time
- **Query rewriting** — LLM reformulates the user's question into a keyword-rich retrieval query before search

### Quality & Safety
- **Context compression** — LLM prunes retrieved chunks down to only sentences relevant to the query, reducing token usage
- **Prompt injection guard** — regex-based detection of common injection patterns; rejected with HTTP 400
- **Output guardrail** — flags low-confidence answers (e.g. "I couldn't find that") with a UI warning badge
- **LLM-as-a-judge evaluation** — on-demand answer quality scoring (1–5) with one-sentence reasoning via `POST /evaluate`

### Observability
- **Query logging** — every query logs latency, BM25 score, embedding score, token counts, eval score, and retrieval strategy to SQLite
- **Metrics endpoint** — `GET /metrics` returns p50/p95 latency, average token usage, average judge score, and total query count
- **Live metrics bar** — frontend displays the observability dashboard inline

### Backend
- **Document state machine** — documents move through `uploading → indexed → expired` states
- **Exponential backoff retry** — Sarvam AI calls retry up to 3× with 1s / 2s / 4s delays
- **Streaming SSE** — answer tokens, retrieval metadata, and query rewrite info streamed to the frontend in real time
- **`DELETE /doc/{doc_id}`** — cleanly removes a document from memory and marks it expired

### Frontend
- **Chunk strategy picker** — three-button pill selector in the header; locked after upload
- **Pipeline stepper** — live 5-step progress indicator (rewrite → retrieve → rerank → generate → done)
- **Query rewrite display** — shows the original query struck through and the rewritten version
- **Context compression delta** — shows before/after token count with % reduction
- **Hybrid score breakdown** — each retrieved chunk shows BM25 score, embedding score, and final cross-encoder score separately
- **Judge score inline** — "rate this answer" button calls `/evaluate` and renders score + reason below the message
- **Observability bar** — collapsible metrics panel in the header showing p50, p95, avg tokens, avg judge score

---

## Concepts Implemented

1. **BM25 / term-based retrieval** — `rag.py` `BM25Okapi`
2. **Embedding-based retrieval** — `rag.py` `SentenceTransformer` + cosine similarity
3. **Chunking strategies** — `rag.py` `chunk_fixed`, `chunk_sentence`, `chunk_paragraph`
4. **Query rewriting** — `main.py` `rewrite_query()`
5. **Re-ranking** — `rag.py` `CrossEncoder` (ms-marco-MiniLM-L-6-v2)
6. **Hybrid retrieval** — `rag.py` `HybridIndex.retrieve()` BM25 + embed fusion
7. **Context compression** — `main.py` LLM-based pruning step inside `/query`
8. **AI-as-a-judge evaluation** — `main.py` `POST /evaluate`
9. **Pointwise evaluation** — `/evaluate` returns 1–5 score + one-sentence reason
10. **REST API design** — `main.py` FastAPI with typed Pydantic request/response models
11. **Async Python** — all I/O is `async`/`await` with `httpx.AsyncClient`
12. **Exponential backoff retry** — `main.py` `call_sarvam()` retries 3× at 1s / 2s / 4s
13. **State machine** — `main.py` `doc_states` dict (`uploading → indexed → expired`)
14. **Prompt injection defense** — `main.py` `check_injection()` regex guard, HTTP 400 on match
15. **Output guardrails** — `main.py` `LOW_CONFIDENCE_PHRASES` post-generation check
16. **Observability** — `metrics.py` + `GET /metrics` endpoint
17. **Token usage tracking** — logged per query in SQLite
18. **Cost tracking** — token counts in metrics (direct proxy for API cost)
19. **Failure rate metrics** — `low_confidence` flag logged and aggregated per query

---

## Project Structure

```
.
├── backend/
│   ├── main.py          # FastAPI app — all endpoints, query pipeline
│   ├── rag.py           # Indexing, hybrid retrieval, reranking
│   ├── metrics.py       # SQLite logger + metrics aggregation
│   ├── requirements.txt
│   └── .env
└── frontend/
    └── app/
        └── page.tsx     # Next.js UI — chat, pipeline panel, eval
```

---

## Setup

### Prerequisites
- Python 3.10+
- Node.js 18+
- A [Sarvam AI](https://sarvam.ai) API key

### Backend

```bash
cd backend

# Install dependencies
pip install -r requirements.txt

# First run downloads ~155MB of models (cached after that):
#   all-MiniLM-L6-v2        (~90MB)  — sentence embeddings
#   ms-marco-MiniLM-L-6-v2  (~65MB)  — cross-encoder reranker

# Create .env
echo "SARVAM_API_KEY=your_key_here" > .env

# Start
uvicorn main:app --reload --port 8000
```

> **Note on startup:** The first time the server starts it will download and cache the two ML models. Subsequent starts load from disk in ~2–3 seconds. Models are loaded once at import time — not per request.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

### requirements.txt

```
fastapi
uvicorn
pymupdf
rank-bm25
httpx
python-multipart
sentence-transformers
torch
cross-encoders
```

---

## API Reference

### `POST /upload`

Upload and index a PDF document.

**Query params:** `strategy` — `fixed` | `sentence` | `paragraph` (default: `fixed`)

**Body:** `multipart/form-data` with `file` field (PDF only)

**Response:**
```json
{
  "doc_id":   "uuid",
  "chunks":   142,
  "filename": "contract.pdf",
  "strategy": "sentence"
}
```

---

### `POST /query`

Query an indexed document. Returns a **Server-Sent Events** stream.

**Body:**
```json
{ "doc_id": "uuid", "question": "What are the termination clauses?" }
```

**SSE events:**

```
data: {"type": "meta", "retrieved": [...], "rewritten_query": "...",
       "original_query": "...", "tokens_before_compression": 840,
       "tokens_after_compression": 312}

data: {"type": "token", "text": "The termination..."}
data: {"type": "token", "text": " clause states..."}

data: {"type": "done", "low_confidence": false, "latency_ms": 1842.3}
```

**`retrieved` chunk shape:**
```json
{
  "chunk_id":    12,
  "text":        "full chunk text…",
  "preview":     "first 20 words…",
  "bm25_score":  8.342,
  "embed_score": 0.871,
  "score":       4.217
}
```

> Prompt injection patterns are rejected with `HTTP 400` before retrieval.

---

### `POST /evaluate`

LLM-as-a-judge scoring for an answer.

**Body:**
```json
{
  "doc_id":   "uuid",
  "question": "What are the termination clauses?",
  "answer":   "The contract may be terminated with 30 days notice…"
}
```

**Response:**
```json
{ "score": 4, "reason": "Answer is faithful to context and addresses the question directly." }
```

Scores: `1` = poor, `3` = acceptable, `5` = excellent. Criteria: faithfulness to context, completeness, conciseness.

---

### `GET /metrics`

Aggregate observability data across all logged queries.

**Response:**
```json
{
  "total_queries":   47,
  "p50_latency_ms":  1620.0,
  "p95_latency_ms":  3840.5,
  "avg_tokens_in":   312.4,
  "avg_tokens_out":  148.7,
  "avg_eval_score":  3.8,
  "avg_bm25_score":  7.231
}
```

---

### `GET /docs`

List all documents and their current state.

**Response:**
```json
{
  "documents": [
    { "doc_id": "uuid", "state": "indexed", "filename": "contract.pdf",
      "strategy": "sentence", "chunks": 142 }
  ]
}
```

---

### `DELETE /doc/{doc_id}`

Remove a document from memory and mark it expired.

**Response:** `{ "deleted": "uuid" }`

---

## How the Pipeline Works

### 1. Chunking (at upload)

Three strategies are available, selected before uploading:

| Strategy | How it splits | Best for |
|----------|---------------|----------|
| `fixed` | Fixed word-count windows (400 words, 50-word overlap) | Dense prose, contracts |
| `sentence` | Sentence-boundary aware, accumulates to ~400 words | Reports, articles |
| `paragraph` | Paragraph breaks (double newline), accumulates to ~400 words | Structured documents |

### 2. Query Rewriting

Before retrieval, the user's question is sent to the LLM with a prompt asking it to produce a keyword-rich reformulation optimised for document search. The rewritten query is used for retrieval; the original question is used for generation. The UI shows both.

### 3. Hybrid Retrieval

For the rewritten query:
- BM25 scores all chunks and normalises to [0, 1]
- `all-MiniLM-L6-v2` encodes the query and computes cosine similarity against all pre-computed chunk embeddings, normalised to [0, 1]
- Scores are fused: `hybrid = 0.5 × bm25_norm + 0.5 × embed_norm`
- Top 10 candidates are selected for reranking

### 4. Cross-Encoder Reranking

`cross-encoder/ms-marco-MiniLM-L-6-v2` scores each (query, chunk) pair jointly — unlike the bi-encoder approach in step 3, the cross-encoder sees both texts together and can model fine-grained interactions. The top 5 by cross-encoder score become the final retrieved set.

### 5. Context Compression

The 5 retrieved chunks are joined and sent to the LLM with a prompt asking it to extract only the sentences relevant to the rewritten query. This typically reduces context by 30–60%, lowering token cost and improving generation quality.

### 6. Generation

The compressed context and original question are sent to Sarvam AI (`sarvam-m`) with streaming enabled. The system prompt restricts answers to document content only. `<think>` tags (chain-of-thought) are stripped from the stream before forwarding to the frontend.

### 7. Output Guardrail

After the full answer is assembled, it is checked against a list of low-confidence phrases. If matched, `low_confidence: true` is sent in the `done` event and the frontend shows a warning badge on the message.

---

## Design Decisions

**Why hybrid retrieval instead of pure embedding?** BM25 is strong on exact keyword matches (critical for legal terminology — case names, section numbers, defined terms). Embeddings handle paraphrase and semantic gaps. Neither alone performs as well as both fused.

**Why a cross-encoder for reranking instead of just using the bi-encoder?** Bi-encoders encode query and document independently; cross-encoders attend across both, catching fine-grained relevance signals the bi-encoder misses. The cost is acceptable here because reranking only runs over the top 10 candidates, not all chunks.

**Why context compression?** Legal PDFs often have chunks that partially match the query (shared keywords, adjacent sections). Compression removes the noise before it reaches the LLM, reducing hallucination risk and token usage.

**Why SQLite for metrics?** Zero operational overhead — no Redis, no Postgres. Adequate for query-level logging at this scale. Swap for a time-series DB (InfluxDB, TimescaleDB) when query volume grows.

---

## Resume Bullet

> *"Built a legal document QA system with hybrid BM25 + embedding retrieval, cross-encoder reranking, LLM-as-a-judge evaluation, context compression, prompt injection defence, exponential backoff retry, a document state machine, and an observability layer tracking p50/p95 latency and token usage — all streaming via SSE to a Next.js frontend with live pipeline visualisation."*

**Things to be ready to discuss in interviews:**
- Why you chose 50/50 fusion weights and how you would tune them (held-out eval set, grid search)
- The difference between bi-encoder retrieval and cross-encoder reranking, and the latency tradeoff
- What BM25 Okapi's `k1` and `b` parameters control and when you would tune them
- How chunking strategy affects retrieval quality for different document types
- How you would extend this to multi-document retrieval (per-doc indexes vs. unified index)
- What the low-confidence guardrail catches and what it misses (false refusals, confident hallucinations)

---

## Extending This Project

| Extension | Concept | Effort |
|-----------|---------|--------|
| Multi-document unified index | Vector DB, hybrid index at scale | Medium |
| Redis caching for repeated queries | Caching principles | Small |
| Streaming eval during generation | Online evaluation | Medium |
| A/B test chunking strategies | A/B testing | Large |
| Bootstrapped evaluation dataset | Bootstrapping reliability | Large |
| Rate limiting per client | Rate limiting | Small |
| Circuit breaker on Sarvam AI | Circuit breaker pattern | Small |