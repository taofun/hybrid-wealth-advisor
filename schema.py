import os
import sqlite3


def init_db(path=None):
    path = path or os.getenv("TRACE_DB", "trace.db")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False)
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS rag_trace (
            trace_id TEXT PRIMARY KEY,
            ts REAL,
            intent TEXT,
            route TEXT,
            retrieved_chunk_ids TEXT,
            tool_name TEXT,
            tool_latency_ms REAL,
            total_latency_ms REAL,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            refused INTEGER,
            badcase_tag TEXT,
            answer_snippet TEXT
        )
        """
    )
    con.commit()
    return con