# AgenticScholar — Implementation Plan

## Project Overview

**AgenticScholar** is a Hybrid Multi-Agent Research Assistant for scientific literature. It orchestrates multiple specialized AI agents to retrieve, reason over, verify, and explain scientific evidence — producing citation-verified, explainable answers to complex research questions.

**Workspace:** `d:\Agentic Scholar`  
**Build strategy:** Incremental, phase-by-phase. Each phase produces a working, testable deliverable.

---

## Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Vector DB | **ChromaDB** | Persistent local storage, Python-native, no server required (vs FAISS which is in-memory only) |
| Dense Embedder | **BAAI/bge-small-en-v1.5** | Higher retrieval quality than MiniLM for academic text; still small (133MB) and fast on CPU |
| NLI (Citation Verify) | **cross-encoder/nli-deberta-v3-small** | Fast, reliable entailment scoring; smaller than roberta-large-mnli with comparable accuracy |
| LLM Backend | Swappable via `.env` | Default: Gemini 2.0 Flash (free tier); fallback: Ollama local |
| Sparse Retrieval | **rank_bm25** | Lightweight, no server, excellent for keyword-heavy academic queries |
| State Machine | **LangGraph** | Explicit agent state graph, native streaming, introspectable execution traces |
| Frontend Framework | **React 19 + Vite + TypeScript** | Per requirements |
| CSS | **TailwindCSS v3 + shadcn/ui** | Per requirements |

---

## Repository Structure

```
d:\Agentic Scholar\
├── backend/
│   ├── app/
│   │   ├── api/              # FastAPI routers
│   │   ├── agents/           # LangGraph agent nodes
│   │   ├── retrieval/        # BM25, Dense, RRF, CrossEncoder
│   │   ├── ingestion/        # arXiv fetch + preprocessing
│   │   ├── evaluation/       # Metrics, benchmarking
│   │   ├── llm/              # LLM adapter (Gemini/Ollama/OpenRouter)
│   │   ├── utils/            # Logging, config, helpers
│   │   └── models/           # Pydantic schemas
│   ├── data/
│   │   ├── chroma_db/        # ChromaDB persistence
│   │   ├── papers/           # Raw arXiv metadata (JSONL)
│   │   └── bm25_index/       # Pickled BM25 index
│   ├── tests/
│   ├── main.py               # Uvicorn entrypoint
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/       # Reusable UI components
│   │   ├── pages/            # Route pages
│   │   ├── hooks/            # Custom React hooks
│   │   ├── store/            # Zustand state
│   │   ├── api/              # React Query + Axios
│   │   └── assets/
│   ├── package.json
│   └── vite.config.ts
├── REPORT/                   # IEEE paper assets, diagrams
├── docker-compose.yml
├── .env.example
├── .gitignore
├── README.md
└── ARCHITECTURE.md
```

---

## Phase 1 — Literature Ingestion & Hybrid Retrieval

> **Goal:** Working retrieval pipeline with arXiv papers, ChromaDB, BM25, RRF, and Cross-Encoder re-ranking.

### 1.1 — Project Scaffolding

#### [NEW] `d:\Agentic Scholar\.env.example`
#### [NEW] `d:\Agentic Scholar\.gitignore`
#### [NEW] `d:\Agentic Scholar\backend\requirements.txt`

Key dependencies:
```
fastapi uvicorn python-dotenv
arxiv chromadb sentence-transformers
rank-bm25 transformers torch
langchain-core langgraph
httpx loguru pydantic
```

---

### 1.2 — arXiv Ingestion Pipeline

#### [NEW] `backend/app/ingestion/arxiv_fetcher.py`
- Fetch papers using the `arxiv` Python library
- Predefined topic queries: `["RAG hallucination", "LLM reasoning", "multi-agent systems", "information retrieval", "NLP benchmarks"]`
- Store: `title`, `authors`, `abstract`, `categories`, `year`, `arxiv_id`, `pdf_url`
- Output: `data/papers/corpus.jsonl`

#### [NEW] `backend/app/ingestion/preprocessor.py`
- Clean text (remove LaTeX math, escape chars)
- Chunk abstracts into passages (max 512 tokens)
- Deduplicate by arxiv_id

---

### 1.3 — ChromaDB Dense Index

#### [NEW] `backend/app/retrieval/dense_retriever.py`
- Load `BAAI/bge-small-en-v1.5` via SentenceTransformers
- Persist collection to `data/chroma_db/`
- Methods: `index_documents(docs)`, `search(query, top_k)`

---

### 1.4 — BM25 Sparse Index

#### [NEW] `backend/app/retrieval/sparse_retriever.py`
- Build BM25Plus index from paper abstracts
- Persist with `pickle` to `data/bm25_index/`
- Methods: `index_documents(docs)`, `search(query, top_k)`

---

### 1.5 — Reciprocal Rank Fusion + Cross-Encoder

#### [NEW] `backend/app/retrieval/fusion.py`
- RRF formula: `score(d) = Σ 1/(k + rank_i(d))` where `k=60`
- Merge dense + sparse ranked lists

#### [NEW] `backend/app/retrieval/reranker.py`
- Load `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Re-score top-20 RRF candidates
- Return final top-K passages

#### [NEW] `backend/app/retrieval/hybrid_retriever.py`
- Orchestrate: BM25 → Dense → RRF → Cross-Encoder
- Returns typed `RetrievalResult` objects

---

### 1.6 — Ingestion + Retrieval Scripts

#### [NEW] `backend/scripts/ingest.py`
- CLI: `python scripts/ingest.py --topics "RAG" "hallucination" --max-results 100`
- Runs fetcher → preprocessor → dense index → BM25 index

#### [NEW] `backend/scripts/test_retrieval.py`
- Run 3 test queries, print top-5 results for each method
- Show comparison: BM25 vs Dense vs Hybrid

---

### 1.7 — Pydantic Models

#### [NEW] `backend/app/models/paper.py`
#### [NEW] `backend/app/models/retrieval.py`

---

## Phase 2 — Multi-Agent Pipeline (LangGraph)

> Implement after Phase 1 is confirmed working.

### Agents
| Agent | Input | Output |
|---|---|---|
| **Planner** | Raw query | Sub-questions list |
| **Query Reformulator** | Sub-question | Improved query string |
| **Retriever** | Query | Top-K evidence passages |
| **Evidence Fusion** | Multiple passage lists | Deduplicated, ranked evidence set |
| **Citation Verifier** | (Claim, Passage) pairs | Entailment labels + confidence |
| **Reviewer** | Evidence + verifications | Final answer with inline citations |
| **Research Gap** *(stretch)* | Evidence set | Identified gaps, future directions |

### State Schema
```python
class AgentState(TypedDict):
    query: str
    sub_questions: list[str]
    reformulated_queries: list[str]
    retrieved_passages: list[RetrievalResult]
    fused_evidence: list[Evidence]
    verified_claims: list[VerifiedClaim]
    final_answer: str
    reasoning_trace: list[TraceStep]
    confidence_score: float
```

---

## Phase 3 — FastAPI Backend

### Endpoints
| Method | Path | Description |
|---|---|---|
| `POST` | `/api/query` | Run full agent pipeline, stream SSE |
| `GET` | `/api/papers` | List indexed papers with filters |
| `GET` | `/api/trace/{session_id}` | Retrieve full reasoning trace |
| `GET` | `/api/evaluation` | Return evaluation metrics |
| `GET` | `/api/health` | Health check |

---

## Phase 4 — React Frontend

### Pages
| Page | Route | Key Components |
|---|---|---|
| Home | `/` | Hero, SearchBox, SuggestedQueries |
| Workspace | `/workspace` | AgentTimeline, EvidencePanel, AnswerPanel |
| Explainability | `/explain` | React Flow agent graph |
| Citations | `/citations` | CitationViewer, PassageHighlighter |
| Evaluation | `/evaluation` | Recharts graphs |

### Design System
- Dark mode primary
- Color palette: Deep navy + Electric blue + Emerald green accents
- Glassmorphism cards, smooth Framer Motion transitions
- Google Fonts: Inter + JetBrains Mono

---

## Phase 5 — Evaluation Module

### Metrics
- **Retrieval:** Precision@5, Recall@5, MRR, nDCG@5
- **Citation Accuracy:** % claims with supporting passage
- **Hallucination Rate:** % unsupported claims
- **Latency:** Per-agent and end-to-end

### Outputs
- `evaluation/results.csv`
- `evaluation/report.md`
- Matplotlib PNG charts

---

## Phase 6 — Docker Deployment

```yaml
# docker-compose.yml
services:
  backend:
    build: ./backend
    ports: ["8000:8000"]
    env_file: .env
    volumes:
      - ./backend/data:/app/data  # persist ChromaDB + BM25
  frontend:
    build: ./frontend
    ports: ["3000:3000"]
```

---

## Phase 7 — Documentation

- `README.md` — Setup, usage, screenshots
- `ARCHITECTURE.md` — Mermaid system diagram, agent interaction diagrams
- `REPORT/` — IEEE paper structure, evaluation tables, poster assets
- Viva Q&A guide

---

## Verification Plan

### Phase 1 Verification
1. Run `python scripts/ingest.py` — confirm JSONL + ChromaDB populated
2. Run `python scripts/test_retrieval.py` — verify meaningful top-5 results
3. Print Precision@5 for a known test query to confirm retrieval quality
4. Show project tree

### Phase 2 Verification
- Run hardcoded query through full agent pipeline
- Print reasoning trace to stdout
- Verify citation verification labels

### Phase 3 Verification
- Swagger UI at `http://localhost:8000/docs`
- Test all endpoints with `curl` or Swagger

### Phase 4 Verification
- Visual inspection via browser screenshot
- All pages navigate correctly

---

## Open Questions (for your review)

> [!IMPORTANT]
> **LLM API Key**: Do you have a **Gemini API key** ready? If yes, Phase 2 can use Gemini 2.0 Flash for the Planner and Reviewer agents. If not, I'll configure Ollama as the default (requires Ollama installed locally with `llama3` or `mistral`).

> [!IMPORTANT]
> **Paper Corpus Size**: The ingestion script will fetch up to **500 papers** per topic from arXiv by default. This takes ~5 minutes and ~200MB disk space. Is that acceptable, or should I start with a smaller corpus (e.g., 50 papers per topic for Phase 1 testing)?

> [!NOTE]
> **GPU availability**: The Cross-Encoder and NLI models run on CPU by default. If you have a CUDA GPU, I can add `device="cuda"` automatically. Do you have a GPU available?

> [!NOTE]
> **Python version**: The backend requires Python 3.11+. I'll verify this before installation, but please confirm your Python version (`python --version`).
