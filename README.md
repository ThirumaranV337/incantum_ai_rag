# Incantum AI RAG Assistant

Full-stack company Q&A RAG application with a **FastAPI** backend (`backend/`) and a **Next.js** streaming chat UI (`frontend/`). Answers are grounded in the Incantum AI knowledge base stored in ChromaDB, retrieved using **Hybrid Search (Dense + BM25 via RRF) + Cross-Encoder Reranking**, and streamed in real time over Server-Sent Events (SSE) with source citations.

---

## Project Structure

```text
incantum_ai_rag/
├── backend/                          # FastAPI RAG API, ChromaDB, SQLite idempotency, Dockerfile
│   ├── config.py                     # dev/prod AppSettings (APP_ENV, chunker, retrieval_mode, reranker)
│   ├── main.py                       # App lifespan, CORS, request_id logging, /, /ui, /health
│   ├── database.py                   # SQLite SQLModel engine (dev_idempotency.db / idempotency.db)
│   ├── check_db.py                   # SQLite table & connectivity check
│   ├── routes/
│   │   ├── ask_router.py             # POST /ask/ SSE streaming (sources/token/done/error) + idempotency
│   │   └── sources_router.py         # GET /sources/ & GET /sources/{file_name}
│   ├── model/                        # Pydantic & SQLModel schemas (ask, health, sources, eval, idempotency)
│   ├── rag_components/
│   │   ├── data_ingestion.py         # Configurable chunkers (recursive_only, header_only, combined) + metadata check
│   │   ├── hybrid_reranker.py        # Hybrid (all-mpnet-base-v2 + BM25 RRF) + CrossEncoder reranker
│   │   └── source_utils.py           # Sanitized SourceChunk formatting & pagination helpers
│   ├── evaluation/evaluate_rag.py    # Multi-index RAG evaluator (Precision@k, nDCG@k, Recall@k, MRR@k, LLM judge)
│   ├── static/                       # Lightweight HTML/CSS SSE chat UI served at GET /ui
│   ├── knowledge/                    # Source PDF(s)
│   ├── vector_db/                    # Persistent ChromaDB collections (dev/<variant>, prod/incantum_company)
│   ├── tests/                        # unittest suite (31 tests: API, eval, ingestion, reranker)
│   ├── Dockerfile
│   └── pyproject.toml
├── frontend/                         # Next.js 16.5.0 (App Router) + Tailwind CSS chat UI
│   ├── src/app/                      # Root layout, globals.css, and page.tsx
│   ├── src/components/               # ChatInterface.tsx ('use client') with collapsible Sources citations
│   ├── src/lib/chatApi.ts            # /health, /sources/, and /ask/ SSE ReadableStream parser
│   ├── tests/chatApi.test.ts         # node:test unit suite (11 tests)
│   ├── Dockerfile
│   └── package.json
├── evaluation/                       # Evaluation & confirmation JSON datasets and benchmark outputs
├── docker-compose.yml                # Combined backend (APP_ENV=prod) + frontend container orchestration
├── specs/                            # API and frontend specifications
├── agents/                           # Agent & review guidelines
├── docs/                             # Reference PDFs and review PDFs
└── Review/                           # Verification reports (review1.md - 2026-12-09_review6.md)
```

---

## Retrieval & Reranking Pipeline

1. **Chunking (`combined` winner):** Splits PDFs by Markdown headers (`#`, `##`, `###`) followed by `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)` and persists chunking/embedding settings in Chroma collection metadata (verified on load).
2. **Stage 1 — Hybrid Candidate Retrieval (`CANDIDATE_K=30`):** Combines dense vector search (`sentence-transformers/all-mpnet-base-v2`) and in-memory Okapi BM25 sparse search using Reciprocal Rank Fusion (`rrf_k=60`).
3. **Stage 2 — Cross-Encoder Reranking (`RETRIEVER_K=5`):** Scores `(question, chunk)` pairs using `cross-encoder/ms-marco-MiniLM-L-12-v2` and forwards the top `5` chunks to Groq (`openai/gpt-oss-120b`).

---

## Environment Configuration

### Backend (`backend/.env`, `backend/.env.dev`, `backend/.env.prod`)
Create `backend/.env` with secrets:

```env
GROQ_API=your_groq_api_key
DATABASE_URL=sqlite:///data/idempotency.db
```

Environment presets (`backend/.env.dev` and `backend/.env.prod`) configure `APP_ENV` (`dev` | `prod`):
- `APP_ENV` — `dev` (uses `vector_db/dev/<variant>` and `data/dev_idempotency.db`) or `prod` (uses `vector_db/prod/incantum_company` and `data/idempotency.db`)
- `CHUNKER_VARIANT` — `combined` (default winner), `header_only`, or `recursive_only`
- `RETRIEVAL_MODE` — `hybrid_rerank` (default) or `bi_encoder`
- `CANDIDATE_K` — hybrid candidate pool size (`30` default)
- `RETRIEVER_K` — final reranked chunks passed to the LLM (`5` default)
- `RERANKER_MODEL` — defaults to `cross-encoder/ms-marco-MiniLM-L-12-v2`
- `GROQ_BASE_URL` — defaults to `https://api.groq.com/openai/v1` (model: `openai/gpt-oss-120b`)
- `ALLOWED_ORIGINS` — comma-separated origins for CORS (defaults to `http://localhost:*` and `http://127.0.0.1:*`)

### Frontend (`frontend/.env.local`, optional)
```env
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000
```
*(Defaults to `http://127.0.0.1:8000` if unset.)*

---

## Run Locally (Without Docker)

### 1. Start the Backend (`http://127.0.0.1:8000`)
```bat
cd /d "C:\Users\Thirumaran V\incantum_ai_rag\backend"
uv sync
uv run uvicorn main:app --reload
```

### 2. Start the Frontend (`http://localhost:3000`)
In a second terminal:
```bat
cd /d "C:\Users\Thirumaran V\incantum_ai_rag\frontend"
npm install
npm run dev
```

Open `http://localhost:3000` in your browser (or `http://127.0.0.1:8000/ui` for the built-in static HTML UI and `http://127.0.0.1:8000/docs` for Swagger UI).

---

## Run with Docker Compose

Build and start both containers (`backend` in `APP_ENV=prod` on port `8000`, `frontend` on port `3000`) from the repository root:

```bat
cd /d "C:\Users\Thirumaran V\incantum_ai_rag"
docker compose up --build
```

- Frontend UI: `http://127.0.0.1:3000`
- Backend Health: `http://127.0.0.1:8000/health`
- Stop containers: `docker compose down`

*(SQLite data inside the backend container is persisted in the `backend_data` Docker volume at `/app/data`.)*

---

## API Endpoints

- `GET /` — Returns `{"message": "Incantum AI RAG API is running"}`.
- `GET /ui` — Serves the built-in HTML/CSS streaming chat page.
- `GET /health` — Returns `{ status, request_id, vectorstore_ready, collection, vector_count }` (`503` if ChromaDB is unavailable).
- `GET /sources/` — Lists indexed knowledge documents, page coverage, and chunk counts (`503` if ChromaDB is unavailable).
- `GET /sources/{file_name}` — Returns paginated sanitized chunk excerpts (`page`, `limit`, `offset`) for a source document (`404` if not found).
- `POST /ask/?question=<text>` — Retrieves hybrid candidates (`30`), reranks with the Cross-Encoder, keeps top `5` chunks, and streams Groq responses as `text/event-stream` SSE events (`sources`, `token`, `done`, `error`). Supports `Idempotency-Key` caching/replay and returns `X-Request-ID`.

---

## Running Tests & Evaluation

### Backend (`backend/`)
```bat
cd /d "C:\Users\Thirumaran V\incantum_ai_rag\backend"
uv run python check_db.py
uv run python -m compileall config.py main.py database.py routes model rag_components logger exception evaluation tests
uv run python -m unittest discover -s tests -v
```

### RAG Evaluation (`backend/`)
```bat
uv run python -m evaluation.evaluate_rag --env prod --variant combined --split test --retrieval-mode hybrid_rerank --candidate-k 30 --ks 4 5 6 8
```

### Frontend (`frontend/`)
```bat
cd /d "C:\Users\Thirumaran V\incantum_ai_rag\frontend"
npm test
npx tsc --noEmit
npm run lint
npm run build
```
