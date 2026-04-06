import sqlite3, time, statistics

DB = "metrics.db"

def _conn():
    c = sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS queries (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts REAL, doc_id TEXT, question TEXT,
        rewritten_query TEXT, retrieval_strategy TEXT,
        bm25_top_score REAL, embed_top_score REAL,
        chunks_retrieved INTEGER, tokens_input INTEGER,
        tokens_output INTEGER, latency_ms REAL,
        eval_score REAL, low_confidence INTEGER
    )""")
    c.commit()
    return c

def log_query(**kwargs):
    c = _conn()
    kwargs.setdefault("ts", time.time())
    cols = ", ".join(kwargs.keys())
    placeholders = ", ".join(["?"] * len(kwargs))
    c.execute(f"INSERT INTO queries ({cols}) VALUES ({placeholders})", list(kwargs.values()))
    c.commit()
    c.close()

def get_summary():
    c = _conn()
    rows = c.execute(
        "SELECT latency_ms, tokens_input, tokens_output, eval_score, bm25_top_score "
        "FROM queries ORDER BY ts DESC LIMIT 200"
    ).fetchall()
    c.close()
    if not rows:
        return {"total_queries": 0}
    latencies = sorted([r[0] for r in rows if r[0]])
    n = len(latencies)
    return {
        "total_queries":  n,
        "p50_latency_ms": round(latencies[max(0, int(n * 0.50) - 1)], 1) if n else None,
        "p95_latency_ms": round(latencies[max(0, int(n * 0.95) - 1)], 1) if n else None,
        "avg_tokens_in":  round(statistics.mean([r[1] for r in rows if r[1]]), 1) if any(r[1] for r in rows) else None,
        "avg_tokens_out": round(statistics.mean([r[2] for r in rows if r[2]]), 1) if any(r[2] for r in rows) else None,
        "avg_eval_score": round(statistics.mean([r[3] for r in rows if r[3]]), 2) if any(r[3] for r in rows) else None,
        "avg_bm25_score": round(statistics.mean([r[4] for r in rows if r[4]]), 3) if any(r[4] for r in rows) else None,
    }