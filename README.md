# 🏦 混合式财富管理投顾助手 (Hybrid Wealth Advisor)

> 基于 **LangGraph 混合智能体** + **通义千问 qwen-plus** + **Gradio** + **FAISS/BM25 混合召回(RRF)** 的动态资产配置与行情分析助手。
> 支持反应式 / 深思熟虑双模切换、上证指数实时行情、用户自定义资产配置录入与比例自动校验。

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Gradio](https://img.shields.io/badge/Gradio-4.44.1-orange)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2.10-green)
![DashScope](https://img.shields.io/badge/LLM-qwen--plus-red)
![RAG](https://img.shields.io/badge/RAG-FAISS%2BBM25%20RRF-purple)
![Deploy](https://img.shields.io/badge/Deploy-腾讯云轻量-00A3FF)

## 📸 在线演示

**公网访问地址（腾讯云轻量应用服务器）**：
http://42.193.190.105:7860

> 部署方式：腾讯云 Lighthouse（Ubuntu 22.04） + systemd 托管 `wealth-advisor.service` + Gradio 监听 `0.0.0.0:7860` + 云防火墙放行 TCP 7860。
> 不再依赖 natapp / cpolar 穿透，直连公网 IP。

---

## 🏗️ 系统架构

```mermaid
flowchart TB
    U[用户浏览器] -->|HTTP :7860| G[Gradio 4.44.1 Web UI]
    G --> P[page.py 入口]
    P --> LG[LangGraph 状态图 StateGraph]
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
- **知识层**：**FAISS（语义向量）+ BM25（字面关键词）双路召回，经 `EnsembleRetriever` 做 RRF（Reciprocal Rank Fusion, c=60, weights=[0.5,0.5]）融合后截 TopK 进 Prompt**；FAISS 离线落盘，BM25 启动时由同一份投顾语料（500/50 切分）内存重建，不落盘
- **工具层**：`requests` 拉上证指数、资产比例自动校验
- **运维层**：systemd 常驻 + 腾讯云轻量防火墙 + ufw 双放行

---

## ⚙️ 环境依赖

见仓库根目录 `requirements.txt`，关键锁定：

- LangChain 矩阵：`langchain==0.2.17` / `langchain-core==0.2.43` / `langchain-community==0.2.17` / `langchain-text-splitters==0.2.4`
- 编排：`langgraph==0.2.10`
- Web：`gradio==4.44.1` + `starlette==0.41.3` + `fastapi==0.115.6` + `jinja2==3.1.4`（避开 TemplateResponse `unhashable dict`）
- HF：`huggingface_hub==0.34.3`（Gradio 4.x 需 `HfFolder`）
- 向量：`faiss-cpu==1.7.4`
- **混合召回**：`rank_bm25==0.2.2`（`BM25Retriever` 底层依赖；`EnsembleRetriever` 在 0.2.17 走 `langchain_community.retrievers` 或 `langchain_classic.retrievers` 兼容导入）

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

# 2. 密钥（systemd 注入，不写死代码）
sudo systemctl edit wealth-advisor.service
# [Service]
# Environment="DASHSCOPE_API_KEY=sk-xxx"

# 3. 启动
sudo systemctl daemon-reload
sudo systemctl enable --now wealth-advisor
ss -tlnp | grep 7860     # 应见 0.0.0.0:7860
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:7860   # 200
```

**云控制台**：轻量实例 → 防火墙 → 添加规则 `TCP 7860 来源 0.0.0.0/0`（或限定自己 IP）。

> 💡 增量更新（只改了 `hybrid_wealth_advisor_langgraph.py` + `requirements.txt`）：
> 本地 `git push` 后，服务器上 `sudo bash /opt/deploy_advisor.sh main` 即可——脚本会比对 `requirements.txt` hash 自动 `pip install rank_bm25` 并重启，FAISS 索引不用重建。

---

## 🧪 本地开发

```bash
source .venv/bin/activate
export DASHSCOPE_API_KEY=sk-xxx
python page.py --server.name 0.0.0.0 --server.port 7860
# 浏览器开 http://127.0.0.1:7860
# 冷启动首个请求会触发 BM25 内存索引构建（读 kb 切 500/50），略慢属正常
```

---

## 📁 目录结构

```
/opt/wealth-advisor
├── page.py                          # Gradio 入口
├── hybrid_wealth_advisor_langgraph.py
│   └── get_retriever()              # FAISS + BM25 → EnsembleRetriever(RRF)
├── build_rag.py                     # 仅建 FAISS 落盘，BM25 不在此落盘
├── requirements.txt                 # 含 rank_bm25==0.2.2
├── .venv/
└── assets/                          # demo 截图可选
```

---

## 🛠️ 常见问题

- **`ERR_CONNECTION_REFUSED`**：先 `ss -tlnp | grep 7860`，无输出 = 服务崩了，看 `journalctl -u wealth-advisor -n 50`
- **`ModuleNotFoundError: langgraph`**：没进 venv，用 `/opt/wealth-advisor/.venv/bin/python`
- **`unhashable type: 'dict'`**：starlette/fastapi 被升到 1.x/0.116+，按上面 requirements 锁回 `0.41.3 / 0.115.6`
- **`Missing frpc_linux_amd64_v0.2`**：`share=True` 才会触发，设 `share=False` 忽略
- **权限错 `Permission denied: site-packages`**：`sudo chown -R ubuntu:ubuntu /opt/wealth-advisor/.venv`
- **`ImportError: cannot import name 'BM25Retriever'`**：确认装了 `rank_bm25`，且导入走 `from langchain_community.retrievers import BM25Retriever`（0.2.17 不在 `langchain.retrievers`）
- **BM25 召回像没生效**：中文需传 `preprocess_func` 正则切词（默认按空格切，中文整段算一个 token）

---

## 📌 访问入口汇总

| 环境 | 地址 |
|---|---|
| 腾讯云生产 | http://42.193.190.105:7860 |
| 本地调试 | http://127.0.0.1:7860 |
| 旧穿透（已弃用） | ~~http://g46a22b5.natappfree.cc/~~ |

---

## 🧠 RAG 召回策略备注（面试/复盘用）

- 主路：FAISS 语义向量，`k=20`
- 补路：BM25 字面关键词，`k=20`，专治基金代码 / 条款号 / 人名等精确查询
- 融合：`EnsembleRetriever(retrievers=[faiss_r, bm25_r], weights=[0.5,0.5])`，内部 RRF 公式 `score(d)=Σ 1/(c+rank_i(d))`，`c=60`
- 截断：融合后取 TopK（3~5）进 Prompt
- 不落盘：BM25 为内存索引，随服务启动重建；语料更新需重启 `wealth-advisor`