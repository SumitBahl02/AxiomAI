# AxiomAI: Agentic Hybrid RAG Assistant with Evals & MCP

> A production-inspired **Agentic Hybrid RAG** system featuring a **LangGraph `StateGraph`** workflow, **BM25 + BGE Dense + Reciprocal Rank Fusion + Cross-Encoder** retrieval, quantitative **RAG evaluation**, and a **Model Context Protocol (MCP)** server.

---

## Architecture Overview

```
React / TypeScript UI  ──▶  FastAPI (/ask, /retrieval/trace, /index/status)
                                    │
                       LangGraph StateGraph / AdaptiveRetriever
                   (Query Rewriting · Strategy Routing · Decomposition)
                                    │
             ┌──────────────────────┼──────────────────────┐
             ▼                      ▼                      ▼
     Hybrid Retrieval         Web Search Fallback    Self-Repairing
   (BM25 + BGE Dense)          (Tavily Client)      Python REPL Agent
             │                                       (3 auto-repairs)
             ▼
  Reciprocal Rank Fusion (k=60)
             │
   Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)
             │
    Grounded Answer + Source Citations
```

Alongside the REST API, `backend/mcp/server.py` exposes AxiomAI's Hybrid RAG search, QA, trace, and index status over the official **MCP Python SDK (`MCPServer`, `stdio` transport)**.

---

## Implemented Capabilities

### 1. Hybrid Retrieval Pipeline (`backend/app/retrieval/`)
- **Lexical Retrieval (`bm25_retriever.py`)**: `BM25Okapi` over shared chunk IDs (`chunk_id`), with regex tokenization, disk persistence (`data/bm25_index.pkl`), and automatic rebuild from ChromaDB on startup.
- **Dense Retrieval (`vector_store.py`)**: `ChromaDB` backed by `BAAI/bge-small-en-v1.5` embeddings with deterministic `chunk_id` deduplication.
- **Reciprocal Rank Fusion (`rrf.py`)**: Pure rank-based fusion (`RRF(d) = sum(1 / (k + rank(d)))`, configurable `RRF_K=60`) without mixing incomparable raw scores.
- **Cross-Encoder Reranking (`reranker.py`)**: Lazy singleton `cross-encoder/ms-marco-MiniLM-L-6-v2` scoring fused candidates on CPU/GPU, with graceful fallback to RRF order when disabled or unavailable.
- **Adaptive Gating & Citations (`adaptive_retriever.py`, `answer_generator.py`)**: Combines local distance gating (`LOCAL_DISTANCE_THRESHOLD=0.6`) with hybrid evidence checks, falls back to Tavily web search for out-of-domain queries, and formats `[Source, Page]` citations.

### 2. LangGraph & FastAPI Backend (`backend/app/`)
- **LangGraph `StateGraph` (`graph/graph.py`, `graph/nodes.py`, `graph/state.py`)**: Compiles `construct_query -> route_query -> (python_node | adaptive_rag_node) -> END`.
- **Pydantic v2 Config & Schemas (`config.py`, `models/retrieval.py`)**: `BaseSettings`-driven configuration and typed `RetrievalTrace` / `IndexStatus` responses.
- **Non-Blocking FastAPI (`main.py`)**: Synchronous ingestion/retrieval offloaded via `starlette.concurrency.run_in_threadpool`; includes `GET /health`, `GET /index/status`, `GET /retrieval/trace`, `POST /ask`, and `POST /reset`.

### 3. Evaluation Harness (`backend/evaluation/`)
- **Deterministic Retrieval Metrics (`metrics/retrieval_metrics.py`)**: `Precision@K`, `Recall@K`, `MRR`, `nDCG@K`, `Context Precision`, and `Context Recall` (skipping unlabeled samples rather than counting them as passes).
- **RAGAS & LLM-as-a-Judge (`metrics/ragas_eval.py`)**: Optional `ragas` evaluation (`faithfulness`, `context_precision`, `context_recall`, `answer_relevancy`) and structured `LLMJudgeEvaluator` kept separate from offline unit tests.
- **Benchmark Runner (`runners/benchmark_retrieval.py`)**: Compares `dense_only`, `bm25_only`, `bm25_dense_rrf`, and `bm25_dense_rrf_cross_encoder` over `datasets/sample_eval_dataset.json` (synthetic fixture; real JEE corpus PDFs are not bundled in `data/`). Latest synthetic run outputs are written to `backend/evaluation/reports/retrieval_benchmark.md`.

### 4. MCP Server (`backend/mcp/`)
- **Tools**: `search_knowledge_base`, `ask_knowledge_base`, `get_retrieval_trace`, `get_index_status` with Pydantic input validation.
- **Resources**: `axiomai://index/status` and `axiomai://retrieval/config` (non-secret read-only snapshots).

---

## Commands

### Install Dependencies
```bash
pip install -r backend/requirements.txt
```

### Run FastAPI Server
```bash
uvicorn backend.app.main:app --reload
```

### Run Automated Tests (CI Suite)
```bash
pytest tests/test_health.py tests/test_vector_store.py tests/test_llm_router.py tests/test_hybrid_retrieval.py tests/test_evaluation.py tests/test_mcp_server.py tests/test_langgraph_and_api.py -v
```

### Run Retrieval Strategy Benchmark
```bash
python -m backend.evaluation.runners.benchmark_retrieval
```

### Start MCP Server (`stdio`)
```bash
python -m backend.mcp.server
```

---

## Known Limitations
- The repository does not bundle copyrighted JEE PDFs in `data/`; `backend/evaluation/datasets/sample_eval_dataset.json` is a synthetic fixture for deterministic testing and strategy comparison.
- Live `/ask` generation and `RAGAS` / `LLMJudgeEvaluator` require configured LLM (`GEMINI_API_KEY` or local Ollama) and `TAVILY_API_KEY` credentials in `backend/.env`.
