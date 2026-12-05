import time, json, uuid
from langchain_core.callbacks import BaseCallbackHandler

class TraceHandler(BaseCallbackHandler):
    def __init__(self, con):
        self.con = con
        self.trace_id = str(uuid.uuid4())
        self.t0 = time.time()
        self.row = dict(trace_id=self.trace_id, ts=self.t0,
            intent=None, route=None, retrieved_chunk_ids=[],
            tool_name=None, tool_latency_ms=0.0,
            total_latency_ms=0.0, prompt_tokens=0,
            completion_tokens=0, refused=0,
            badcase_tag=None, answer_snippet="")
        self._tool_t0 = {}

    def on_chain_start(self, serialized, inputs, *, run_id, **kw):
        if isinstance(inputs, dict):
            self.row["intent"] = inputs.get("query_type")
            self.row["route"]  = inputs.get("processing_mode")

    def on_retriever_end(self, documents, *, run_id, **kw):
        self.row["retrieved_chunk_ids"] = [
            d.metadata.get("chunk_id") or d.metadata.get("doc_id") for d in documents
        ]

    def on_tool_start(self, serialized, input_str, *, run_id, **kw):
        name = (serialized or {}).get("name", "tool")
        self.row["tool_name"] = name
        self._tool_t0[name] = time.time()

    def on_tool_end(self, output, *, run_id, **kw):
        n = self.row["tool_name"]
        if n in self._tool_t0:
            self.row["tool_latency_ms"] = (time.time()-self._tool_t0[n])*1000

    def on_llm_end(self, response, *, run_id, **kw):
        llm_out = getattr(response, "llm_output", None) or {}
        usage = llm_out.get("token_usage", {}) or {}
        self.row["prompt_tokens"]   = usage.get("prompt_tokens", 0)
        self.row["completion_tokens"] = usage.get("completion_tokens", 0)
        try:
            txt = response.generations[0][0].text or ""
        except Exception:
            txt = ""
        self.row["answer_snippet"] = txt[:120]
        if "非库内口径" in txt or "知识库暂无" in txt:
            self.row["refused"] = 1

    def flush(self, badcase_tag=None):
        self.row["total_latency_ms"] = (time.time()-self.t0)*1000
        self.row["badcase_tag"] = badcase_tag
        r = dict(self.row)
        r["retrieved_chunk_ids"] = json.dumps(r["retrieved_chunk_ids"], ensure_ascii=False)
        self.con.execute("""INSERT OR REPLACE INTO rag_trace VALUES
            (:trace_id,:ts,:intent,:route,:retrieved_chunk_ids,:tool_name,
             :tool_latency_ms,:total_latency_ms,:prompt_tokens,
             :completion_tokens,:refused,:badcase_tag,:answer_snippet)""", r)
        self.con.commit()