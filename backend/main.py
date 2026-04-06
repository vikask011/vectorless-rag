import os, re, uuid, time, asyncio, httpx, json
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from rag import ingest_pdf, get_context_with_meta, indexes
from metrics import log_query, get_summary

load_dotenv()

app = FastAPI(title="Legal RAG API — Sarvam AI")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SARVAM_API_KEY = os.environ.get("SARVAM_API_KEY", "")
SARVAM_URL     = "https://api.sarvam.ai/v1/chat/completions"
MODEL          = "sarvam-m"

if not SARVAM_API_KEY:
    print("WARNING: SARVAM_API_KEY is not set in .env — API calls will fail")

INJECTION_PATTERNS = [
    r"ignore (previous|all|prior) instructions",
    r"you are now",
    r"forget (everything|your|the) (instructions|context|system)",
    r"<\|.*?\|>",
    r"###\s*(instruction|system|prompt)",
]

# ── Document state machine ───────────────────────────────────────────────────
doc_states: dict[str, dict] = {}

SYSTEM_PROMPT = (
    "You are a legal/research document assistant. "
    "Answer questions using ONLY the provided document context. "
    "If the answer isn't in the context, say 'I couldn't find that in the document.' "
    "Be concise and cite relevant parts when useful."
)

REWRITE_PROMPT = (
    "Rewrite the following question to improve retrieval from a legal/research document. "
    "Make it more specific and keyword-rich. Return ONLY the rewritten question, nothing else.\n\n"
    "Question: {question}"
)

EVAL_PROMPT = (
    "Rate this answer on a scale of 1–5 based on: faithfulness to the context, completeness, and conciseness.\n"
    "Return ONLY a JSON object: {{\"score\": <1-5>, \"reason\": \"<one sentence>\"}}\n\n"
    "Context:\n{context}\n\nQuestion: {question}\n\nAnswer: {answer}"
)

LOW_CONFIDENCE_PHRASES = [
    "i couldn't find", "not in the document", "i don't know",
    "no information", "cannot find",
]


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).lstrip()


def check_injection(text: str) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in INJECTION_PATTERNS)


async def call_sarvam(messages: list, retries: int = 3):
    headers = {"api-subscription-key": SARVAM_API_KEY, "Content-Type": "application/json"}
    payload = {"model": MODEL, "stream": False, "messages": messages}
    for attempt in range(retries):
        try:
            async with httpx.AsyncClient(timeout=60) as client:
                resp = await client.post(SARVAM_URL, json=payload, headers=headers)
                resp.raise_for_status()
                return resp.json()
        except (httpx.HTTPError, httpx.TimeoutException) as e:
            print(f"Sarvam API error (attempt {attempt+1}): {e}")
            if attempt == retries - 1:
                raise
            await asyncio.sleep(2 ** attempt)


async def rewrite_query(question: str) -> str:
    try:
        data = await call_sarvam([{"role": "user", "content": REWRITE_PROMPT.format(question=question)}])
        return data["choices"][0]["message"]["content"].strip()
    except Exception:
        return question


# ── Health check ─────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL, "api_key_set": bool(SARVAM_API_KEY)}


# ── Upload ───────────────────────────────────────────────────────────────────

class UploadResponse(BaseModel):
    doc_id: str
    chunks: int
    filename: str
    strategy: str

@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...), strategy: str = "fixed"):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(400, "Only PDF files supported")
    if strategy not in ("fixed", "sentence", "paragraph"):
        raise HTTPException(400, "strategy must be fixed | sentence | paragraph")
    pdf_bytes = await file.read()
    if len(pdf_bytes) == 0:
        raise HTTPException(400, "Uploaded file is empty")
    doc_id = str(uuid.uuid4())
    doc_states[doc_id] = {"state": "uploading", "filename": file.filename, "strategy": strategy}
    try:
        chunk_count = ingest_pdf(doc_id, pdf_bytes, strategy)
    except Exception as e:
        doc_states.pop(doc_id, None)
        raise HTTPException(500, f"Failed to index PDF: {e}")
    doc_states[doc_id]["state"] = "indexed"
    doc_states[doc_id]["chunks"] = chunk_count
    return {"doc_id": doc_id, "chunks": chunk_count, "filename": file.filename, "strategy": strategy}


# ── Query ────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    doc_id: str
    question: str

@app.post("/query")
async def query(req: QueryRequest):
    if doc_states.get(req.doc_id, {}).get("state") != "indexed":
        raise HTTPException(404, "Document not found or not ready")
    if check_injection(req.question):
        raise HTTPException(400, "Query rejected: possible prompt injection detected")
    if not SARVAM_API_KEY:
        raise HTTPException(500, "SARVAM_API_KEY not configured")

    start = time.time()
    rewritten = await rewrite_query(req.question)

    try:
        context, retrieved = get_context_with_meta(req.doc_id, rewritten)
    except ValueError as e:
        raise HTTPException(404, str(e))

    compress_prompt = (
        f"From the following text, extract ONLY the sentences directly relevant to: '{rewritten}'. "
        f"Return the extracted sentences with no preamble.\n\n{context}"
    )
    try:
        comp_data = await call_sarvam([{"role": "user", "content": compress_prompt}])
        compressed_context = comp_data["choices"][0]["message"]["content"].strip()
    except Exception:
        compressed_context = context

    tokens_in_estimate = len(compressed_context.split()) + len(req.question.split())

    payload_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"Context:\n{compressed_context}\n\nQuestion: {req.question}"},
    ]

    async def stream():
        meta = json.dumps({
            "type": "meta",
            "retrieved": retrieved,
            "rewritten_query": rewritten,
            "original_query": req.question,
            "tokens_before_compression": len(context.split()),
            "tokens_after_compression":  len(compressed_context.split()),
        })
        yield f"data: {meta}\n\n"

        buffer = ""
        inside_think = False
        full_answer = ""

        try:
            async with httpx.AsyncClient(timeout=120) as client:
                async with client.stream(
                    "POST", SARVAM_URL,
                    json={"model": MODEL, "stream": True, "messages": payload_messages},
                    headers={"api-subscription-key": SARVAM_API_KEY, "Content-Type": "application/json"}
                ) as resp:
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        data = line[6:]
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                            delta = chunk["choices"][0]["delta"].get("content", "")
                            if not delta:
                                continue
                            buffer += delta
                            if "<think>" in buffer and "</think>" in buffer:
                                buffer = strip_think(buffer)
                                inside_think = False
                            elif "<think>" in buffer and "</think>" not in buffer:
                                inside_think = True
                                continue
                            if not inside_think and buffer:
                                full_answer += buffer
                                yield f"data: {json.dumps({'type': 'token', 'text': buffer})}\n\n"
                                buffer = ""
                        except Exception:
                            continue
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

        low_conf = any(p in full_answer.lower() for p in LOW_CONFIDENCE_PHRASES)
        latency  = round((time.time() - start) * 1000, 1)
        tokens_out_estimate = len(full_answer.split())

        try:
            log_query(
                doc_id=req.doc_id, question=req.question, rewritten_query=rewritten,
                retrieval_strategy=doc_states.get(req.doc_id, {}).get("strategy", "fixed"),
                bm25_top_score=retrieved[0]["bm25_score"] if retrieved else None,
                embed_top_score=retrieved[0]["embed_score"] if retrieved else None,
                chunks_retrieved=len(retrieved), tokens_input=tokens_in_estimate,
                tokens_output=tokens_out_estimate, latency_ms=latency,
                low_confidence=int(low_conf),
            )
        except Exception:
            pass

        yield f"data: {json.dumps({'type': 'done', 'low_confidence': low_conf, 'latency_ms': latency})}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


# ── Evaluate ─────────────────────────────────────────────────────────────────

class EvalRequest(BaseModel):
    doc_id: str
    question: str
    answer: str

@app.post("/evaluate")
async def evaluate(req: EvalRequest):
    try:
        _, retrieved = get_context_with_meta(req.doc_id, req.question)
        context = "\n\n".join(r["text"] for r in retrieved[:3])
    except ValueError:
        raise HTTPException(404, "Document not found")
    prompt = EVAL_PROMPT.format(context=context, question=req.question, answer=req.answer)
    try:
        data  = await call_sarvam([{"role": "user", "content": prompt}])
        raw   = data["choices"][0]["message"]["content"].strip()
        clean = re.sub(r"```json|```", "", raw).strip()
        result = json.loads(clean)
        try:
            log_query(doc_id=req.doc_id, question=req.question, eval_score=result.get("score"))
        except Exception:
            pass
        return result
    except Exception as e:
        raise HTTPException(500, f"Evaluation failed: {e}")


# ── Metrics ──────────────────────────────────────────────────────────────────

@app.get("/metrics")
async def metrics():
    return get_summary()


# ── Document management ──────────────────────────────────────────────────────

@app.get("/docs")
async def list_docs():
    return {"documents": [{"doc_id": k, **v} for k, v in doc_states.items()]}

@app.delete("/doc/{doc_id}")
async def delete_doc(doc_id: str):
    if doc_id not in doc_states:
        raise HTTPException(404, "Document not found")
    doc_states[doc_id]["state"] = "expired"
    indexes.pop(doc_id, None)
    return {"deleted": doc_id}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)