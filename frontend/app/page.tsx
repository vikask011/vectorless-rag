"use client";
import { useState, useRef, useEffect } from "react";

const API = "http://127.0.0.1:8000";

type Message = {
  role: "user" | "assistant";
  content: string;
  evalResult?: EvalResult | null;
  lowConfidence?: boolean;
};
type Chunk = {
  chunk_id:    number;
  text:        string;
  score:       number;
  bm25_score:  number;
  embed_score: number;
  preview:     string;
};
type EvalResult = { score: number; reason: string };
type Metrics = {
  total_queries:  number;
  p50_latency_ms: number | null;
  p95_latency_ms: number | null;
  avg_tokens_in:  number | null;
  avg_tokens_out: number | null;
  avg_eval_score: number | null;
  avg_bm25_score: number | null;
};

const steps = ["idle", "rewriting", "retrieving", "generating", "done"] as const;
type Step = typeof steps[number];

const STEP_LABELS: Record<Step, string> = {
  idle:       "Awaiting query",
  rewriting:  "Rewriting query",
  retrieving: "Hybrid retrieval + reranking",
  generating: "Generating answer",
  done:       "Complete",
};

type ChunkStrategy = "fixed" | "sentence" | "paragraph";

export default function Home() {
  const [docId, setDocId]                 = useState<string | null>(null);
  const [filename, setFilename]           = useState("");
  const [totalChunks, setTotalChunks]     = useState(0);
  const [chunkStrategy, setChunkStrategy] = useState<ChunkStrategy>("fixed");
  const [messages, setMessages]           = useState<Message[]>([]);
  const [input, setInput]                 = useState("");
  const [loading, setLoading]             = useState(false);
  const [uploading, setUploading]         = useState(false);
  const [retrieved, setRetrieved]         = useState<Chunk[]>([]);
  const [activeChunk, setActiveChunk]     = useState<number | null>(null);
  const [expandedChunk, setExpandedChunk] = useState<number | null>(null);
  const [step, setStep]                   = useState<Step>("idle");
  const [rewrittenQuery, setRewrittenQuery] = useState<string>("");
  const [originalQuery, setOriginalQuery]   = useState<string>("");
  const [compression, setCompression]       = useState<{ before: number; after: number } | null>(null);
  const [latencyMs, setLatencyMs]           = useState<number | null>(null);
  const [metrics, setMetrics]               = useState<Metrics | null>(null);
  const [showMetrics, setShowMetrics]       = useState(false);
  const [evalLoadingIdx, setEvalLoadingIdx] = useState<number | null>(null);
  const [backendError, setBackendError]     = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // Check backend health on mount
  useEffect(() => {
    fetch(`${API}/health`)
      .then(r => r.json())
      .then(d => {
        if (!d.api_key_set) setBackendError("SARVAM_API_KEY not set in backend .env");
        else setBackendError(null);
      })
      .catch(() => setBackendError("Cannot reach backend at http://localhost:8000 — is it running?"));
  }, []);

  async function fetchMetrics() {
    try {
      const r = await fetch(`${API}/metrics`);
      setMetrics(await r.json());
    } catch {}
  }

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setRetrieved([]);
    setStep("idle");
    setRewrittenQuery("");
    setCompression(null);
    setLatencyMs(null);
    const form = new FormData();
    form.append("file", file);
    try {
      const res  = await fetch(`${API}/upload?strategy=${chunkStrategy}`, { method: "POST", body: form });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Upload failed" }));
        setMessages([{ role: "assistant", content: `Upload error: ${err.detail}` }]);
        setUploading(false);
        return;
      }
      const data = await res.json();
      setDocId(data.doc_id);
      setFilename(data.filename);
      setTotalChunks(data.chunks);
      setMessages([{
        role: "assistant",
        content: `Ready — ${data.chunks} chunks indexed from "${data.filename}" using ${data.strategy} chunking.`,
      }]);
    } catch {
      setMessages([{ role: "assistant", content: "Upload failed — is the backend running?" }]);
    }
    setUploading(false);
  }

  async function handleEval(msgIdx: number) {
    const assistantMsg = messages[msgIdx];
    const userMsg      = messages[msgIdx - 1];
    if (!assistantMsg || !userMsg || !docId) return;
    setEvalLoadingIdx(msgIdx);
    try {
      const r = await fetch(`${API}/evaluate`, {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          doc_id:   docId,
          question: userMsg.content,
          answer:   assistantMsg.content,
        }),
      });
      const result: EvalResult = await r.json();
      setMessages(m => m.map((msg, i) => i === msgIdx ? { ...msg, evalResult: result } : msg));
    } catch {}
    setEvalLoadingIdx(null);
  }

  async function handleSend() {
    if (!input.trim() || !docId || loading) return;
    const question = input.trim();
    setInput("");
    setRetrieved([]);
    setActiveChunk(null);
    setExpandedChunk(null);
    setRewrittenQuery("");
    setOriginalQuery(question);
    setCompression(null);
    setLatencyMs(null);
    setStep("rewriting");
    setMessages(m => [...m, { role: "user", content: question }]);
    setLoading(true);

    let res: Response;
    try {
      res = await fetch(`${API}/query`, {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ doc_id: docId, question }),
      });
    } catch {
      setMessages(m => [...m, { role: "assistant", content: "Network error — is the backend running on port 8000?" }]);
      setLoading(false);
      setStep("idle");
      return;
    }

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Unknown error" }));
      setMessages(m => [...m, { role: "assistant", content: `Error: ${err.detail}` }]);
      setLoading(false);
      setStep("idle");
      return;
    }

    const reader  = res.body!.getReader();
    const decoder = new TextDecoder();
    let buffer = "", answer = "", answerStarted = false;
    let localLowConfidence = false;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        try {
          const event = JSON.parse(line.slice(6));

          if (event.type === "meta") {
            setRetrieved(event.retrieved);
            setRewrittenQuery(event.rewritten_query || "");
            setCompression({
              before: event.tokens_before_compression,
              after:  event.tokens_after_compression,
            });
            setStep("retrieving");
            event.retrieved.forEach((_: Chunk, i: number) => {
              setTimeout(() => setActiveChunk(event.retrieved[i].chunk_id), i * 160);
            });
            setTimeout(() => setStep("generating"), event.retrieved.length * 160 + 200);

          } else if (event.type === "token") {
            if (!answerStarted) {
              setMessages(m => [...m, { role: "assistant", content: "" }]);
              answerStarted = true;
            }
            answer += event.text;
            setMessages(m => {
              const u = [...m];
              u[u.length - 1] = { ...u[u.length - 1], content: answer };
              return u;
            });

          } else if (event.type === "error") {
            setMessages(m => [...m, { role: "assistant", content: `Stream error: ${event.message}` }]);

          } else if (event.type === "done") {
            localLowConfidence = !!event.low_confidence;
            setMessages(m => {
              const u = [...m];
              u[u.length - 1] = { ...u[u.length - 1], lowConfidence: localLowConfidence };
              return u;
            });
            setLatencyMs(event.latency_ms ?? null);
            setStep("done");
          }
        } catch {}
      }
    }
    setLoading(false);
    setStep("done");
  }

  const maxScore       = retrieved.length > 0 ? Math.max(...retrieved.map(r => r.score)) : 1;
  const currentStepIdx = steps.indexOf(step);

  function scoreColor(score: number, max: number) {
    const pct = max > 0 ? score / max : 0;
    if (pct > 0.75) return "var(--accent)";
    if (pct > 0.4)  return "var(--text-2)";
    return "var(--text-3)";
  }

  function evalScoreColor(score: number) {
    if (score >= 4) return "#16a34a";
    if (score >= 3) return "#d97706";
    return "#dc2626";
  }

  return (
    <>
      <style suppressHydrationWarning>{`
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Serif:wght@400;600&display=swap');
        * { box-sizing: border-box; margin: 0; padding: 0; }
        :root {
          --bg:           #f7f6f2;
          --surface:      #ffffff;
          --border:       #e4e2da;
          --border-strong:#c8c5bb;
          --text:         #1a1917;
          --text-2:       #6b6860;
          --text-3:       #aaa89e;
          --accent:       #2563eb;
          --accent-bg:    #eff4ff;
          --warn:         #d97706;
          --warn-bg:      #fffbeb;
          --error:        #dc2626;
          --error-bg:     #fef2f2;
          --mono:  'IBM Plex Mono', monospace;
          --serif: 'IBM Plex Serif', Georgia, serif;
        }
        body { background: var(--bg); color: var(--text); font-family: var(--serif); }
        ::-webkit-scrollbar { width: 4px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: var(--border-strong); border-radius: 2px; }
        .chunk-card { transition: border-color 0.25s, background 0.25s, box-shadow 0.25s; }
        .chunk-card:hover { border-color: var(--border-strong) !important; }
        .chunk-card.active { border-color: var(--accent) !important; background: var(--accent-bg) !important; box-shadow: 0 0 0 3px rgba(37,99,235,0.08); }
        .bar-fill  { transition: width 0.6s cubic-bezier(.4,0,.2,1); }
        .send-btn  { transition: background 0.15s, opacity 0.15s; }
        .send-btn:hover:not(:disabled) { background: #1d4ed8 !important; }
        .step-dot  { transition: background 0.3s; }
        .pill-btn  { cursor: pointer; border: 1px solid var(--border-strong); border-radius: 4px;
                     padding: 3px 9px; font-family: var(--mono); font-size: 10px;
                     color: var(--text-2); background: var(--bg); transition: all 0.15s; }
        .pill-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
        .pill-btn:hover:not(.active) { border-color: var(--accent); color: var(--accent); }
        .eval-btn { cursor: pointer; border: 1px solid var(--border); border-radius: 4px;
                    padding: 3px 10px; font-family: var(--mono); font-size: 10px;
                    color: var(--text-3); background: transparent; transition: all 0.15s; }
        .eval-btn:hover { border-color: var(--accent); color: var(--accent); }
        .metrics-btn { cursor: pointer; border: 1px solid var(--border-strong); border-radius: 5px;
                       padding: 5px 12px; font-family: var(--mono); font-size: 11px;
                       color: var(--text-2); background: var(--surface); transition: all 0.15s; }
        .metrics-btn:hover { border-color: var(--accent); color: var(--accent); }
        input:focus { border-color: var(--accent) !important; outline: none; box-shadow: 0 0 0 3px rgba(37,99,235,0.1); }
      `}</style>

      <div style={{ height: "100vh", display: "flex", flexDirection: "column", background: "var(--bg)" }}>

        {/* ── Backend error banner ── */}
        {backendError && (
          <div style={{ background: "var(--error-bg)", borderBottom: "1px solid #fecaca", padding: "0.5rem 1.5rem", fontFamily: "var(--mono)", fontSize: 12, color: "var(--error)", flexShrink: 0 }}>
            ⚠ {backendError}
          </div>
        )}

        {/* ── Header ── */}
        <header style={{ height: 56, borderBottom: "1px solid var(--border)", display: "flex", alignItems: "center", padding: "0 1.5rem", gap: 12, background: "var(--surface)", flexShrink: 0 }}>
          <span style={{ fontFamily: "var(--serif)", fontWeight: 600, fontSize: 17, letterSpacing: "-0.3px" }}>LexRAG</span>
          <span style={{ fontFamily: "var(--mono)", fontSize: 10, color: "var(--text-3)", letterSpacing: "0.12em" }}>Hybrid · Rerank · Sarvam AI</span>

          <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: 10 }}>
            {docId && (
              <span style={{ fontFamily: "var(--mono)", fontSize: 11, color: "var(--accent)", background: "var(--accent-bg)", padding: "3px 10px", borderRadius: 4 }}>
                {filename} · {totalChunks} chunks
              </span>
            )}

            <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
              <span style={{ fontFamily: "var(--mono)", fontSize: 10, color: "var(--text-3)", marginRight: 2 }}>chunk:</span>
              {(["fixed", "sentence", "paragraph"] as ChunkStrategy[]).map(s => (
                <button
                  suppressHydrationWarning
                  key={s}
                  className={`pill-btn${chunkStrategy === s ? " active" : ""}`}
                  onClick={() => setChunkStrategy(s)}
                  disabled={uploading}
                >
                  {s}
                </button>
              ))}
            </div>

            <button
              suppressHydrationWarning
              className="metrics-btn"
              onClick={async () => { await fetchMetrics(); setShowMetrics(v => !v); }}
            >
              {showMetrics ? "hide metrics" : "metrics ↗"}
            </button>

            <label style={{ cursor: "pointer" }}>
              <span style={{
                fontFamily: "var(--mono)", fontSize: 11,
                border: "1px solid var(--border-strong)", borderRadius: 5,
                padding: "5px 12px", color: "var(--text-2)",
                background: "var(--surface)", display: "inline-block",
                cursor: "pointer",
              }}>
                {uploading ? "Indexing…" : docId ? "Change PDF" : "+ Upload PDF"}
              </span>
              <input
                suppressHydrationWarning
                type="file"
                accept=".pdf"
                onChange={handleUpload}
                style={{ display: "none" }}
              />
            </label>
          </div>
        </header>

        {/* ── Metrics overlay bar ── */}
        {showMetrics && metrics && (
          <div style={{ background: "var(--surface)", borderBottom: "1px solid var(--border)", padding: "0.65rem 1.5rem", display: "flex", gap: 32, alignItems: "center", flexShrink: 0 }}>
            <span style={{ fontFamily: "var(--mono)", fontSize: 10, color: "var(--text-3)", letterSpacing: "0.1em", textTransform: "uppercase" }}>Observability</span>
            {[
              { label: "Queries",     value: String(metrics.total_queries ?? "—") },
              { label: "p50 latency", value: metrics.p50_latency_ms != null ? `${metrics.p50_latency_ms}ms` : "—" },
              { label: "p95 latency", value: metrics.p95_latency_ms != null ? `${metrics.p95_latency_ms}ms` : "—" },
              { label: "Avg tokens↑", value: metrics.avg_tokens_in  != null ? String(metrics.avg_tokens_in)  : "—" },
              { label: "Avg tokens↓", value: metrics.avg_tokens_out != null ? String(metrics.avg_tokens_out) : "—" },
              { label: "Avg judge",   value: metrics.avg_eval_score != null ? `${metrics.avg_eval_score}/5`  : "—" },
              { label: "Avg BM25",    value: metrics.avg_bm25_score != null ? String(metrics.avg_bm25_score) : "—" },
            ].map(({ label, value }) => (
              <div key={label}>
                <p style={{ fontFamily: "var(--mono)", fontSize: 9, color: "var(--text-3)", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 2 }}>{label}</p>
                <p style={{ fontFamily: "var(--mono)", fontSize: 13, color: "var(--text)" }}>{value}</p>
              </div>
            ))}
          </div>
        )}

        {/* ── Body ── */}
        <div style={{ flex: 1, display: "grid", gridTemplateColumns: "1fr 380px", minHeight: 0 }}>

          {/* LEFT: Chat */}
          <div style={{ display: "flex", flexDirection: "column", minHeight: 0, borderRight: "1px solid var(--border)" }}>

            <div style={{ flex: 1, overflowY: "auto", padding: "2rem 2.5rem", display: "flex", flexDirection: "column", gap: 24 }}>
              {messages.length === 0 && (
                <div style={{ margin: "auto", textAlign: "center", color: "var(--text-3)", fontFamily: "var(--mono)", fontSize: 12, lineHeight: 2 }}>
                  <p>Upload a PDF to begin</p>
                  <p style={{ marginTop: 8, fontSize: 11 }}>Choose a chunk strategy before uploading — it cannot be changed after indexing.</p>
                </div>
              )}

              {messages.map((m, i) => (
                <div key={i} style={{ display: "flex", flexDirection: "column", gap: 6, alignItems: m.role === "user" ? "flex-end" : "flex-start" }}>
                  <span style={{ fontFamily: "var(--mono)", fontSize: 10, color: "var(--text-3)", letterSpacing: "0.1em", textTransform: "uppercase" }}>
                    {m.role === "user" ? "you" : "lexrag"}
                  </span>

                  <div style={{
                    maxWidth: "82%",
                    background: m.role === "user" ? "var(--surface)" : "transparent",
                    border:     m.role === "user" ? "1px solid var(--border)" : "none",
                    borderRadius: m.role === "user" ? 10 : 0,
                    padding:    m.role === "user" ? "10px 16px" : 0,
                    fontSize: 14, lineHeight: 1.8,
                    color: "var(--text)", whiteSpace: "pre-wrap",
                    fontFamily: "var(--serif)",
                  }}>
                    {m.content || (loading && i === messages.length - 1
                      ? <span style={{ color: "var(--accent)", fontFamily: "var(--mono)" }}>▋</span>
                      : "")}
                  </div>

                  {m.role === "assistant" && m.lowConfidence && (
                    <div style={{ fontFamily: "var(--mono)", fontSize: 10, color: "var(--warn)", background: "var(--warn-bg)", border: "1px solid #fde68a", borderRadius: 4, padding: "3px 10px" }}>
                      ⚠ Low confidence — answer may not be in the document
                    </div>
                  )}

                  {m.role === "assistant" && m.content && step === "done" && i > 0 && messages[i - 1]?.role === "user" && (
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      {!m.evalResult && (
                        <button
                          suppressHydrationWarning
                          className="eval-btn"
                          disabled={evalLoadingIdx === i}
                          onClick={() => handleEval(i)}
                        >
                          {evalLoadingIdx === i ? "judging…" : "rate this answer ↗"}
                        </button>
                      )}
                      {m.evalResult && (
                        <span style={{ fontFamily: "var(--mono)", fontSize: 11, color: evalScoreColor(m.evalResult.score) }}>
                          judge: {m.evalResult.score}/5 — {m.evalResult.reason}
                        </span>
                      )}
                    </div>
                  )}
                </div>
              ))}
              <div ref={bottomRef} />
            </div>

            {/* Input row */}
            <div style={{ padding: "1rem 1.5rem 1.25rem", borderTop: "1px solid var(--border)", background: "var(--surface)", display: "flex", gap: 8, flexShrink: 0 }}>
              <input
                suppressHydrationWarning
                value={input}
                onChange={e => setInput(e.target.value)}
                onKeyDown={e => e.key === "Enter" && handleSend()}
                placeholder={docId ? "Ask a question about the document…" : "Upload a PDF first"}
                disabled={!docId || loading}
                style={{
                  flex: 1, background: "var(--bg)",
                  border: "1px solid var(--border)", borderRadius: 8,
                  padding: "9px 14px", color: "var(--text)",
                  fontSize: 14, fontFamily: "var(--serif)",
                  transition: "border-color 0.15s",
                }}
              />
              <button
                suppressHydrationWarning
                className="send-btn"
                onClick={handleSend}
                disabled={!docId || loading || !input.trim()}
                style={{
                  background: "var(--accent)", color: "#fff",
                  border: "none", borderRadius: 8,
                  padding: "9px 20px", fontSize: 13,
                  fontFamily: "var(--mono)", cursor: "pointer",
                  fontWeight: 500,
                  opacity: (!docId || !input.trim()) ? 0.4 : 1,
                }}
              >
                {loading ? "…" : "Ask"}
              </button>
            </div>
          </div>

          {/* RIGHT: Internals panel */}
          <div style={{ display: "flex", flexDirection: "column", minHeight: 0, background: "var(--surface)" }}>

            <div style={{ padding: "1.1rem 1.25rem", borderBottom: "1px solid var(--border)", flexShrink: 0 }}>
              <p style={{ fontFamily: "var(--mono)", fontSize: 10, color: "var(--text-3)", letterSpacing: "0.12em", textTransform: "uppercase", marginBottom: 12 }}>Pipeline</p>
              <div style={{ display: "flex", flexDirection: "column" }}>
                {steps.map((s, i) => {
                  const isActive = s === step;
                  const isDone   = currentStepIdx > i;
                  return (
                    <div key={s} style={{ display: "flex", alignItems: "center", gap: 10, padding: "6px 0", borderLeft: `2px solid ${isDone || isActive ? "var(--accent)" : "var(--border)"}`, paddingLeft: 12, opacity: i > currentStepIdx ? 0.35 : 1, transition: "opacity 0.3s" }}>
                      <span className="step-dot" style={{ width: 7, height: 7, borderRadius: "50%", background: isDone || isActive ? "var(--accent)" : "var(--border-strong)", flexShrink: 0 }} />
                      <span style={{ fontFamily: "var(--mono)", fontSize: 11, color: isActive ? "var(--accent)" : isDone ? "var(--text-2)" : "var(--text-3)", fontWeight: isActive ? 500 : 400 }}>
                        {i + 1}. {STEP_LABELS[s]}
                      </span>
                      {isActive && step !== "done" && <span style={{ marginLeft: "auto", fontFamily: "var(--mono)", fontSize: 10, color: "var(--accent)" }}>●</span>}
                      {isDone && <span style={{ marginLeft: "auto", fontFamily: "var(--mono)", fontSize: 10, color: "var(--accent)" }}>✓</span>}
                    </div>
                  );
                })}
              </div>

              {rewrittenQuery && rewrittenQuery !== originalQuery && (
                <div style={{ marginTop: 12, padding: "8px 10px", background: "var(--bg)", borderRadius: 6, border: "1px solid var(--border)" }}>
                  <p style={{ fontFamily: "var(--mono)", fontSize: 9, color: "var(--text-3)", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: 5 }}>Query rewrite</p>
                  <p style={{ fontFamily: "var(--mono)", fontSize: 10, color: "var(--text-3)", marginBottom: 4 }}>
                    <span style={{ textDecoration: "line-through" }}>{originalQuery}</span>
                  </p>
                  <p style={{ fontFamily: "var(--mono)", fontSize: 10, color: "var(--accent)", lineHeight: 1.5 }}>{rewrittenQuery}</p>
                </div>
              )}

              {compression && (
                <div style={{ marginTop: 8, display: "flex", gap: 8, alignItems: "center" }}>
                  <span style={{ fontFamily: "var(--mono)", fontSize: 9, color: "var(--text-3)", textTransform: "uppercase", letterSpacing: "0.08em" }}>Context compression</span>
                  <span style={{ fontFamily: "var(--mono)", fontSize: 11, color: "var(--text-2)" }}>
                    {compression.before} → <span style={{ color: "var(--accent)" }}>{compression.after}</span> tokens
                    <span style={{ color: "var(--text-3)", marginLeft: 4 }}>
                      ({Math.round((1 - compression.after / compression.before) * 100)}% reduced)
                    </span>
                  </span>
                </div>
              )}
            </div>

            {/* Chunks list */}
            <div style={{ flex: 1, overflowY: "auto", padding: "1.1rem 1.25rem" }}>
              <p style={{ fontFamily: "var(--mono)", fontSize: 10, color: "var(--text-3)", letterSpacing: "0.12em", textTransform: "uppercase", marginBottom: 12 }}>
                Retrieved chunks{retrieved.length > 0 ? ` · ${retrieved.length} of ${totalChunks}` : ""}
              </p>

              {retrieved.length === 0 && (
                <p style={{ fontFamily: "var(--mono)", fontSize: 11, color: "var(--text-3)", lineHeight: 1.7 }}>
                  Ask a question — hybrid BM25 + embedding retrieval will score all {totalChunks || "…"} chunks, then a cross-encoder reranks the top results.
                </p>
              )}

              {retrieved.map((chunk, idx) => {
                const isActive   = activeChunk === chunk.chunk_id;
                const isExpanded = expandedChunk === chunk.chunk_id;
                const pct        = maxScore > 0 ? (chunk.score / maxScore) * 100 : 0;
                const isTop      = idx === 0;

                return (
                  <div
                    key={chunk.chunk_id}
                    className={`chunk-card${isActive ? " active" : ""}`}
                    onClick={() => setExpandedChunk(isExpanded ? null : chunk.chunk_id)}
                    style={{ marginBottom: 8, border: "1px solid var(--border)", borderRadius: 8, padding: "10px 12px", cursor: "pointer", background: "var(--bg)" }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                      <span style={{ fontFamily: "var(--mono)", fontSize: 10, color: "var(--text-3)" }}>
                        chunk #{chunk.chunk_id}
                        {isTop && <span style={{ marginLeft: 6, color: "var(--accent)", fontWeight: 500 }}>· top match</span>}
                      </span>
                      <span style={{ fontFamily: "var(--mono)", fontSize: 11, color: isTop ? "var(--accent)" : "var(--text-2)", fontWeight: isTop ? 500 : 400 }}>
                        {chunk.score.toFixed(3)}
                      </span>
                    </div>

                    <div style={{ height: 2, background: "var(--border)", borderRadius: 1, marginBottom: 6 }}>
                      <div className="bar-fill" style={{ height: "100%", width: `${pct}%`, background: isTop ? "var(--accent)" : "var(--border-strong)", borderRadius: 1 }} />
                    </div>

                    {(chunk.bm25_score != null || chunk.embed_score != null) && (
                      <div style={{ display: "flex", gap: 12, marginBottom: 7 }}>
                        {chunk.bm25_score != null && (
                          <span style={{ fontFamily: "var(--mono)", fontSize: 9, color: scoreColor(chunk.bm25_score, maxScore) }}>
                            bm25 {chunk.bm25_score.toFixed(3)}
                          </span>
                        )}
                        {chunk.embed_score != null && (
                          <span style={{ fontFamily: "var(--mono)", fontSize: 9, color: scoreColor(chunk.embed_score, 1) }}>
                            emb {chunk.embed_score.toFixed(3)}
                          </span>
                        )}
                      </div>
                    )}

                    <p style={{ fontFamily: "var(--mono)", fontSize: 11, color: "var(--text-2)", lineHeight: 1.65, margin: 0 }}>
                      {isExpanded ? chunk.text : chunk.preview}
                    </p>
                    <p style={{ fontFamily: "var(--mono)", fontSize: 10, color: "var(--text-3)", marginTop: 7, marginBottom: 0 }}>
                      {isExpanded ? "▲ collapse" : "▼ show full chunk"}
                    </p>
                  </div>
                );
              })}
            </div>

            {/* Stats footer */}
            {retrieved.length > 0 && (
              <div style={{ borderTop: "1px solid var(--border)", padding: "0.85rem 1.25rem", display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 8, flexShrink: 0 }}>
                {[
                  { label: "Top CE score", value: maxScore.toFixed(3),                     accent: true  },
                  { label: "Chunks used",  value: `${retrieved.length} / ${totalChunks}`,  accent: false },
                  { label: "Latency",      value: latencyMs != null ? `${latencyMs}ms` : "—", accent: false },
                  { label: "Model",        value: "sarvam-m",                               accent: false },
                  { label: "Chunk mode",   value: chunkStrategy,                            accent: false },
                  { label: "Retrieval",    value: "hybrid+rerank",                          accent: false },
                ].map(({ label, value, accent }) => (
                  <div key={label}>
                    <p style={{ fontFamily: "var(--mono)", fontSize: 9, color: "var(--text-3)", marginBottom: 3, letterSpacing: "0.08em", textTransform: "uppercase" }}>{label}</p>
                    <p style={{ fontFamily: "var(--mono)", fontSize: 12, color: accent ? "var(--accent)" : "var(--text)", fontWeight: accent ? 500 : 400 }}>{value}</p>
                  </div>
                ))}
              </div>
            )}

          </div>
        </div>
      </div>
    </>
  );
}