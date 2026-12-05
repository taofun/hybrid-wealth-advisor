# 🏦 混合式财富管理投顾助手 (Hybrid Wealth Advisor)

> 基于 **LangGraph 混合智能体** + **通义千问 qwen-plus** + **Gradio** + **FAISS/BM25 混合召回(RRF)** + **请求级 Trace 落库** 的动态资产配置与行情分析助手。
> 支持反应式 / 深思熟虑双模切换、上证指数实时行情、用户自定义资产配置录入、比例自动校验，以及全链路可观测性。

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Gradio](https://img.shields.io/badge/Gradio-4.44.1-orange)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2.10-green)
![LLM](https://img.shields.io/badge/LLM-qwen--plus-red)
![RAG](https://img.shields.io/badge/RAG-FAISS%2BBM25%20RRF-purple)
![Trace](https://img.shields.io/badge/Trace-SQLite-4169E1)
![Deploy](https://img.shields.io/badge/Deploy-腾讯云轻量-00A3FF)

---

## 📸 在线演示

**公网访问地址（腾讯云轻量应用服务器）**：
http://42.193.190.105:7860

> 部署方式：腾讯云 Lighthouse（Ubuntu 22.04） + systemd 托管 `wealth-advisor.service` + Gradio 监听 `0.0.0.0:7860` + 云防火墙放行 TCP 7860。
> 不依赖 natapp / cpolar 穿透，直连公网 IP。

---

## 🧩 核心能力

- **LangGraph 双模路由**：结构化输出分类后，动态进入 ReAct 反应式链路或 Deliberate 深思熟虑链路。
- **混合检索 RAG**：FAISS 语义向量 + BM25 字面关键词，经 `EnsembleRetriever` 做 RRF 融合。
- **Tool Calling**：接入上证指数实时行情，主通道失败自动降级备用源。
- **投顾约束**：客户资产比例 Pydantic 校验、非库内口径拒答、回答附 chunk 引用。
- **请求级 Trace**：LangChain `BaseCallbackHandler` 抓取 chain / retriever / tool / llm 事件，落 SQLite，支持重启后排障。
- **公网部署闭环**：systemd + ufw + 云防火墙 + 环境变量密钥注入 + 依赖锁定。

---

## 🏗️ 系统架构

```mermaid
flowchart TB
    U[用户浏览器] -->|HTTP :7860| G[Gradio 4.44.1 Web UI]
    G --> P[page.py 入口]
    P --> T[TraceHandler 新建 trace_id]
    T --> LG[LangGraph 状态图 StateGraph]
    LG --> M1[反应式节点 ReAct]
    LG --> M2[深思熟虑节点 Deliberate]
    M1 --> Q[qwen-plus via DashScope]
    M2 --> Q
    M1 --> R[混合召回 EnsembleRetriever]
    M2 --> R
    R --> F[(FAISS 向量库<br/>语义召回 k=20)]
    R --> B[BM25Retriever<br/>关键词召回 k=20]
    R --> RR[RRF 融合 c=60<br/>weights 0.5/0.5]
    P --> C[资产配置校验模块]
    C --> S[上证指数实时行情 requests]
    Q --> LG
    R --> LG
    LG --> G
    T --> DB[(SQLite rag_trace<br/>trace_id/route/chunk/tool/token/refused)]
    G --> U

    subgraph 部署层
        SD[systemd wealth-advisor.service]
        FW[腾讯云防火墙 TCP 7860]
        UFW[ufw allow 7860/tcp]
    end
    SD -.托管.-> P
    FW -.入站.-> G
    UFW -.主机层.-> G
```

**分层说明**

- **接入层**：Gradio 4.44.1，`server_name=0.0.0.0`，`share=False`
- **编排层**：LangGraph `StateGraph`，双模路由（反应式 / 深思熟虑）
- **模型层**：阿里云百炼 `qwen-plus`，密钥走 `DASHSCOPE_API_KEY` 环境变量
- **知识层**：FAISS 语义向量 + BM25 字面关键词，经 `EnsembleRetriever` 做 RRF 融合后截 TopK 进 Prompt
- **工具层**：`requests` 拉上证指数、资产比例自动校验
- **观测层**：`TraceHandler(BaseCallbackHandler)` 抓链路事件，落 `/opt/wealth-advisor/trace.db`
- **运维层**：systemd 常驻 + 腾讯云轻量防火墙 + ufw 双放行

---

## 🧠 RAG 召回策略

- **主路**：FAISS 语义向量，`k=20`
- **补路**：BM25 字面关键词，`k=20`，专治基金代码 / 条款号 / 人名等精确查询
- **融合**：`EnsembleRetriever(retrievers=[faiss_r, bm25_r], weights=[0.5,0.5])`
- **RRF 公式**：`score(d)=Σ 1/(c+rank_i(d))`，`c=60`
- **截断**：融合后取 TopK（3~5）进 Prompt
- **语料一致性**：BM25 为内存索引，随服务启动由同一份投顾语料（500/50 切分）重建；FAISS 离线落盘。语料更新需重启 `wealth-advisor`

---

## 🔍 Trace 可观测性设计

每次 Gradio 请求都会生成唯一 `trace_id`，通过：

```python
app.invoke(config={"callbacks": [TraceHandler(trace_id)]})
```

挂载到 LangGraph 全链路。`TraceHandler` 继承 `BaseCallbackHandler`，覆盖：

- `on_chain_start/end/error`：记录路由、总耗时、异常
- `on_retriever_start/end/error`：记录召回 chunk_id 列表
- `on_tool_start/end/error`：记录工具名与耗时
- `on_llm_start/end/error`：记录 token 用量、LLM 耗时

落库表 `rag_trace` 字段：

| 字段 | 含义 |
|---|---|
| `trace_id` | 请求唯一 ID |
| `route` | react / deliberate |
| `retrieved_chunk_ids` | RRF 融合后最终召回 |
| `tool_latency` | 工具耗时 JSON |
| `total_latency` | 请求总耗时 |
| `token` | prompt/completion/total JSON |
| `refused` | 是否拒答 0/1 |
| `error` | 异常信息 |

---

## ⚙️ 环境依赖

见仓库根目录 `requirements.txt`，关键锁定：

- LangChain 矩阵：`langchain==0.2.17` / `langchain-core==0.2.43` / `langchain-community==0.2.17` / `langchain-text-splitters==0.2.4`
- 编排：`langgraph==0.2.10`
- Web：`gradio==4.44.1` + `starlette==0.41.3` + `fastapi==0.115.6` + `jinja2==3.1.4`
- HF：`huggingface_hub==0.34.3`
- 向量：`faiss-cpu==1.7.4`
- 混合召回：`rank_bm25==0.2.2`
- Trace：Python 内置 `sqlite3`

Python 推荐 **3.10 / 3.11**。

---

## 🚀 部署（腾讯云轻量 Ubuntu）

```bash
# 1. 代码与虚拟环境
sudo mkdir -p /opt/wealth-advisor
cd /opt/wealth-advisor
git clone git@github.com:taofun/hybrid-wealth-advisor.git .
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -i [](@replace=10001)

# 2. 初始化 Trace 表
python -c "from trace_store import init_db; init_db()"

# 3. 密钥（systemd 注入，不写死代码）
sudo systemctl edit wealth-advisor.service
# [Service]
# Environment="DASHSCOPE_API_KEY=sk-xxx"
# Environment="TRACE_DB=/opt/wealth-advisor/trace.db"

# 4. 启动
sudo systemctl daemon-reload
sudo systemctl enable --now wealth-advisor
ss -tlnp | grep 7860
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:7860
```

**云控制台**：轻量实例 → 防火墙 → 添加规则 `TCP 7860 来源 0.0.0.0/0`（或限定自己 IP）。

> 💡 增量更新：本地 `git push` 后，服务器执行 `sudo bash /opt/deploy_advisor.sh main`，脚本会比对 `requirements.txt` hash 自动安装依赖、执行 `init_db()` 并重启服务。

---

## 📁 目录结构

```text
/opt/wealth-advisor
├── page.py                          # Gradio 入口
├── hybrid_wealth_advisor_langgraph.py
│   └── get_retriever()              # FAISS + BM25 → EnsembleRetriever(RRF)
├── trace_store.py                   # SQLite 建表 / 写入 / 查询
├── tracer.py                        # BaseCallbackHandler 实现
├── build_rag.py                     # 构建 FAISS 落盘
├── requirements.txt
├── trace.db                         # 请求级 Trace 数据库
├── .venv/
└── assets/
```

---

## 🧪 本地开发

```bash
source .venv/bin/activate
export DASHSCOPE_API_KEY=sk-xxx
export TRACE_DB=./trace.db
python -c "from trace_store import init_db; init_db()"
python page.py --server.name 0.0.0.0 --server.port 7860
```

浏览器打开 http://127.0.0.1:7860 。

冷启动首个请求会触发 BM25 内存索引构建（读 kb 切 500/50），略慢属正常。

---

## 📊 Trace 查询命令

### 看总行数

```bash
python -c "import sqlite3,os; print(sqlite3.connect(os.getenv('TRACE_DB','/opt/wealth-advisor/trace.db')).execute('select count(*) from rag_trace').fetchone())"
```

### 看最近一条完整记录

```bash
python - <<'PY'
import sqlite3, os
db = os.getenv('TRACE_DB', '/opt/wealth-advisor/trace.db')
conn = sqlite3.connect(db)
conn.row_factory = sqlite3.Row
row = conn.execute("select * from rag_trace order by rowid desc limit 1").fetchone()
print({k: row[k] for k in row.keys()})
PY
```

### 看路由分布 / 拒答数 / 平均耗时

```bash
python - <<'PY'
import sqlite3, os
db = os.getenv('TRACE_DB', '/opt/wealth-advisor/trace.db')
conn = sqlite3.connect(db)
print("route:", conn.execute("select route,count(*) from rag_trace group by route").fetchall())
print("refused:", conn.execute("select sum(refused) from rag_trace").fetchone())
print("avg_latency:", conn.execute("select avg(total_latency) from rag_trace").fetchone())
PY
```

### 装了 sqlite3 CLI 也可直接查

```bash
sqlite3 -header -line /opt/wealth-advisor/trace.db \
"select * from rag_trace order by rowid desc limit 1;"
```

---

## 🛠️ 常见问题

- **`ERR_CONNECTION_REFUSED`**：`ss -tlnp | grep 7860` 无输出 = 服务崩了，看 `journalctl -u wealth-advisor -n 50`
- **`ModuleNotFoundError: langgraph`**：没进 venv，用 `/opt/wealth-advisor/.venv/bin/python`
- **`unhashable type: 'dict'`**：starlette/fastapi 被升到高版本，锁回 `0.41.3 / 0.115.6`
- **`no such table: rag_trace`**：部署后没执行 `init_db()`，跑一次 `python -c "from trace_store import init_db; init_db()"`
- **`ImportError: BM25Retriever`**：确认装了 `rank_bm25`，导入走 `from langchain_community.retrievers import BM25Retriever`
- **BM25 召回像没生效**：中文需传 `preprocess_func` 正则切词，默认按空格切会把整句当一个 token
- **token 字段为空**：流式模式下部分网关不回 usage，先关 streaming 对照；或从 `response.generations[0][0].message.response_metadata.usage` 兜底取
- **trace 没写入**：确认 `app.invoke(..., config={"callbacks":[h]})` 挂了 handler，且 `h.flush()` 在请求结束前执行

---

## 📌 访问入口汇总

| 环境 | 地址 |
|---|---|
| 腾讯云生产 | http://42.193.190.105:7860 |
| 本地调试 | http://127.0.0.1:7860 |
| Trace DB | `/opt/wealth-advisor/trace.db` |
| 旧穿透（已弃用） | ~~http://g46a22b5.natappfree.cc/~~ |

