# Incantum AI RAG Assistant

Full-stack company Q&A RAG application with a **FastAPI** backend (`backend/`) and a **Next.js** streaming chat UI (`frontend/`). Answers are grounded in the Incantum AI knowledge base stored in ChromaDB, retrieved using **Hybrid Search (Dense + BM25 via RRF) + Cross-Encoder Reranking**, and streamed in real time over Server-Sent Events (SSE) with source citations.

---

## Project Structure

```text
incantum_ai_rag/
├── backend/                          # FastAPI RAG API, ChromaDB, SQLite idempotency, Dockerfile
│   ├── logger/logger.py              # Single-line JSON logs to stdout + secret/path/email/phone redaction (redact_text, scrub_pii)
│   ├── config.py                     # dev/prod AppSettings (APP_ENV, RETRIEVER_K=8, cache, token budget, sampling, alerts)
│   ├── main.py                       # App lifespan, CORS, request_id logging, /, /ui, /health
│   ├── database.py                   # SQLite SQLModel engine (idempotency, trace_spans, feedback, answer_cache, online_eval)
│   ├── check_db.py                   # SQLite table & connectivity check
│   ├── routes/
│   │   ├── auth.py                   # Reusable X-API-Key FastAPI dependency (verify_api_key)
│   │   ├── rate_limit.py             # Reusable per-API-key slowapi rate limiter & 429 handler
│   │   ├── ask_router.py             # POST /ask/ SSE streaming (Standard & agentic=true LangChain ChatOpenAI agent) + API key auth + rate limit + idempotency + TTL cache + spans/sampling
│   │   ├── feedback_router.py        # POST /feedback/ thumbs up/down + negative-feedback sampling linkage
│   │   ├── sources_router.py         # GET /sources/ & GET /sources/{file_name}
│   │   └── traces_router.py          # GET /traces/, /traces/ui dashboard, /traces/score-samples, /traces/golden-candidates
│   ├── model/                        # Pydantic & SQLModel schemas (ask, health, sources, eval, idempotency, trace)
│   ├── rag_components/
│   │   ├── data_ingestion.py         # Configurable chunkers (recursive_only, header_only, combined), metadata check, force_rebuild
│   │   ├── hybrid_reranker.py        # Dense/Hybrid + CrossEncoder reranker + timing & score spread stats
│   │   └── source_utils.py           # Sanitized SourceChunk formatting & pagination helpers
│   ├── tool/                         # LangChain tools (search_docs, get_document [ge=1, le=30], optional ENABLE_CALCULATE_TOOL=false calculate), 30s timeout & guardrails (guardrails.py)
│   ├── evaluation/evaluate_rag.py    # Provenance-tracked, 4-mode, token-budget & calibrated-judge (qwen/qwen3.8-27b) evaluator
│   ├── logger/logger.py              # Single-line JSON logs to stdout + secret/PII redaction (redact_text, scrub_pii)
│   ├── static/                       # Lightweight HTML/CSS SSE chat UI with feedback buttons served at GET /ui
│   ├── knowledge/                    # Source PDF(s)
│   ├── vector_db/                    # Local ChromaDB collections (excluded from Docker context; rebuilt at container startup)
│   ├── tests/                        # unittest suite (66 tests: API, traces, auto live eval, cache, budget, alerts, PII, eval, ingestion, reranker, rag_tool, guardrails)
│   ├── Dockerfile
│   └── pyproject.toml
├── frontend/                         # Next.js 16.5.0 (App Router) + Tailwind CSS chat UI
│   ├── src/app/                      # Root layout, globals.css, and page.tsx
│   ├── src/components/               # ChatInterface.tsx ('use client') + right-side SourcesPanel.tsx citation sidebar, Agentic RAG toggle & thumbs up/down feedback
│   ├── src/lib/chatApi.ts            # /health, /sources/, /feedback/, and /ask/ SSE ReadableStream parser
│   ├── tests/chatApi.test.ts         # node:test unit suite (14 tests)
│   ├── Dockerfile
│   └── package.json
├── evaluation/                       # v2.0/v3.0 JSONL + rag_vs_agentic_multihop.json datasets, calibration, EVALUATION_REPORT.md, LATENCY_COST_REPORT.md, run JSONs
├── .github/workflows/ci.yml          # GitHub Actions CI: CPU install, HF cache, lint/tsc/tests/build, 10q gate, docker-smoke, audits
├── docker-compose.yml                # Backend (APP_ENV=prod, RETRIEVER_K=8, vector_db + hf_cache volumes) + frontend orchestration
├── specs/                            # API and frontend specifications
├── agents/                           # Agent & review guidelines
├── docs/                             # Threat model (threat-model.md), experiment log (experiments.md), and reference PDFs
├── CONTRIBUTING.md                   # Contributor workflow and mandatory README update rule
└── Review/                           # Verification reports (review1.md - 2026-12-17_review10.md)
```

---

## Retrieval & Reranking Pipeline

1. **Chunking (`combined` winner):** Splits PDFs by Markdown headers (`#`, `##`, `###`) followed by `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)` and persists chunking/embedding settings in Chroma collection metadata (verified on load).
2. **Stage 1 — Hybrid Candidate Retrieval (`CANDIDATE_K=30`):** Combines dense vector search (`sentence-transformers/all-mpnet-base-v2`) and in-memory Okapi BM25 sparse search using Reciprocal Rank Fusion (`rrf_k=60`).
3. **Stage 2 — Cross-Encoder Reranking (`RETRIEVER_K=8`):** Scores `(question, chunk)` pairs using `cross-encoder/ms-marco-MiniLM-L-12-v2` and forwards the top `8` chunks to Groq (`openai/gpt-oss-120b`). Reranking stays ON by default (`hybrid_rerank`) because `dev` `top_k=8` tuning reaches `0.9601` Recall@8 (`0.9583` multi-doc synthesis vs `0.7500` dense); set `RETRIEVAL_MODE=dense` for a `<100 ms` retrieval fallback.

---

## Environment Configuration

### Backend (`backend/.env`, `backend/.env.dev`, `backend/.env.prod`)
Create `backend/.env` with secrets:

```env
GROQ_API=your_groq_api_key
API_KEY=your_api_key_for_ask_endpoint
DATABASE_URL=sqlite:///data/idempotency.db
```

Environment presets (`backend/.env.dev` and `backend/.env.prod`) configure `APP_ENV` (`dev` | `prod`):
- `APP_ENV` — `dev` (uses `vector_db/dev/<variant>` and `data/dev_idempotency.db`) or `prod` (uses `vector_db/prod/incantum_company` and `data/idempotency.db`)
- `CHUNKER_VARIANT` — `combined` (default winner), `header_only`, or `recursive_only`
- `RETRIEVAL_MODE` — `hybrid_rerank` (default), `dense_rerank` (dense + Cross-Encoder, no BM25), `hybrid`, `dense` (or legacy `bi_encoder`)
- `CANDIDATE_K` — candidate pool size (`30` default)
- `RETRIEVER_K` — final reranked chunks passed to the LLM (`8` default; tuned from `5/6/8/10` on `dev`)
- `RERANKER_MODEL` — defaults to `cross-encoder/ms-marco-MiniLM-L-12-v2`
- `REBUILD_ON_STARTUP` — `false` by default (including `docker-compose.yml`) so ChromaDB is built from `backend/knowledge/` when missing and verified by saved chunking metadata when present; set `true` to force rebuild
- `REBUILD_ON_MISMATCH` — `false` by default (strict verification raises on chunking metadata mismatch; set `true` to rebuild automatically on mismatch)
- `GROQ_BASE_URL` — defaults to `https://api.groq.com/openai/v1` (model: `openai/gpt-oss-120b`)
- `ANSWER_CACHE_ENABLED` / `ANSWER_CACHE_TTL_SECONDS` — SQLite TTL answer cache (`true`, `3600` seconds default)
- `CONTEXT_TOKEN_BUDGET` — `cl100k_base` formatted context token budget (`1200` tokens default; `0` = unlimited)
- `ONLINE_EVAL_SAMPLE_RATE` — fraction of completed requests sampled into `online_eval_samples` (`0.20` default)
- `AUTO_LIVE_EVAL_ENABLED` / `AUTO_LIVE_EVAL_JUDGE_MODEL` — asynchronous background SQLite judge for sampled `/ask/` answers and `"down"` feedback (`true`, `qwen/qwen3.8-27b` default; `0 ms` SSE blocking)
- `ALERT_MAX_ERROR_RATE`, `ALERT_MAX_P95_MS`, `ALERT_MAX_COST_PER_QUERY_USD`, `ALERT_MIN_FEEDBACK_UP_RATIO` — threshold alert rules (`0.10`, `5000.0`, `0.005`, `0.60`)
- `ALLOWED_ORIGINS` — comma-separated origins for CORS (defaults to `http://localhost:*` and `http://127.0.0.1:*`)
- `API_KEY` — shared API key required in the `X-API-Key` header for `POST /ask/`, `POST /feedback/`, `/sources*`, and `/traces*` (`401` if missing or invalid)
- **Strict Production Env Validation (`APP_ENV=prod`):** When `APP_ENV=prod`, `backend/config.py` (`validate_prod_env()`) requires non-empty values for `APP_ENV`, `CHUNKER_VARIANT`, `RETRIEVAL_MODE`, `CANDIDATE_K`, `RETRIEVER_K`, `RERANKER_MODEL`, `REBUILD_ON_STARTUP`, `REBUILD_ON_MISMATCH`, `DATABASE_URL`, `API_KEY`, and `GROQ_API` (failing fast instead of falling back to defaults; also verified in CI). `docker-compose.yml` also requires non-empty `NEXT_PUBLIC_API_BASE_URL` in root `.env`.
- `RATE_LIMIT_ENABLED` / `RATE_LIMIT_ASK` — per-API-key rate limiting on `POST /ask/` via `slowapi` (`true`, `10/minute` default; returns `429 Too Many Requests` when exceeded)

### Frontend (`frontend/.env.local` & root `.env` for Docker Compose)
```env
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000
```
*(Put `NEXT_PUBLIC_API_BASE_URL` in `frontend/.env.local` for local Next.js dev and in the repo-root `.env` for `docker-compose.yml`; defaults to `http://127.0.0.1:8000` if unset. Docker Compose also reads `backend/.env` and `backend/.env.prod` via `env_file`.)*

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

*(Host `vector_db/` is excluded via `backend/.dockerignore`. On first startup with an empty `backend_vector_db` named volume at `/app/vector_db`, the backend builds the `prod` ChromaDB index from `backend/knowledge/` PDFs; on subsequent restarts, saved chunking metadata is verified and the persisted index is reused without re-embedding. HuggingFace embedding and reranker weights are persisted in `backend_hf_cache` at `/home/appuser/.cache/huggingface`, and SQLite data is persisted in `backend_data` at `/app/data`.)*

---

## API Endpoints

- `GET /` — Returns `{"message": "Incantum AI RAG API is running"}`.
- `GET /ui` — Serves the built-in HTML/CSS streaming chat page.
- `GET /health` — Returns `{ status, request_id, vectorstore_ready, collection, vector_count }` (`503` if ChromaDB is unavailable).
- `GET /sources/` — Requires `X-API-Key` (`401` if missing or invalid); lists indexed knowledge documents, page coverage, and chunk counts (`503` if ChromaDB is unavailable).
- `GET /sources/{file_name}` — Requires `X-API-Key` (`401` if missing or invalid); returns paginated sanitized chunk excerpts (`page`, `limit`, `offset`) for a source document (`404` if not found).
- `POST /ask/?question=<text>` — Requires `X-API-Key` header (`401` if missing or invalid), enforces `question` `max_length=1000` (`422` if longer), and enforces per-API-key rate limiting (`RATE_LIMIT_ASK`, `10/minute` default, `429 Too Many Requests` + `Retry-After` when exceeded); checks TTL answer cache (`answer_cache`), retrieves hybrid candidates (`30`), reranks with the Cross-Encoder (`RETRIEVER_K=8`), applies `CONTEXT_TOKEN_BUDGET=1200`, streams Groq responses as `text/event-stream` SSE events (`sources`, `token`, `done`, `error`), logs JSON stage/alert events to `stdout`, samples traces for online eval, and persists redacted spans (`TraceSpanRecord`) to SQLite.
- `POST /feedback/` — Requires `X-API-Key` (`401` if missing or invalid); records thumbs-up / thumbs-down feedback (`{ request_id, vote, comment? }`) with PII scrubbing, flags downvoted traces in `online_eval_samples`, and triggers background judging when `AUTO_LIVE_EVAL_ENABLED=true`.
- `GET /traces/` & `GET /traces/ui` — Require `X-API-Key` (`401` if missing or invalid); query SQLite observability KPIs (requests, error rate, end-to-end & per-stage `p50`/`p95`, tokens, USD cost, cache hit rate, retrieval score spread, feedback counts, active threshold alerts, sampled evals, and redacted spans).
- `POST /traces/score-samples` & `GET /traces/golden-candidates` — Require `X-API-Key` (`401` if missing or invalid); score unjudged `online_eval_samples` via `qwen/qwen3.8-27b` (also executed asynchronously in the background for sampled/`down` entries when `AUTO_LIVE_EVAL_ENABLED=true`) and export PII-scrubbed golden-set candidates.

> **Security Headers & Redaction:** All HTTP responses include `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`, and `redact_text()` masks secrets, host paths, emails, and phone numbers. See `docs/threat-model.md`, `docs/experiments.md`, and `CONTRIBUTING.md`.

---

## Running Tests & Evaluation

### Backend (`backend/`)
```bat
cd /d "C:\Users\Thirumaran V\incantum_ai_rag\backend"
uv run python check_db.py
uvx ruff check --isolated --select E,F --ignore E501 config.py main.py database.py routes model rag_components logger exception evaluation tests
uvx mypy --python-executable .venv/Scripts/python.exe --explicit-package-bases --ignore-missing-imports config.py main.py database.py routes model rag_components logger exception evaluation
uv run python -m compileall config.py main.py database.py routes model rag_components logger exception evaluation tests
uv run python -m unittest discover -s tests -v
```

### RAG Evaluation & CI Gate (`backend/`)
```bat
REM CI 10-question retrieval-only gate (no LLM calls, builds fresh index from PDFs, enforces loose thresholds)
uv run python -m evaluation.evaluate_rag --dataset ..\evaluation\rag_eval_v3.jsonl --split dev --limit 10 --mode retrieval --env dev --variant combined --vector-db-path ..\scratch_ci_db --rebuild --retrieval-mode hybrid_rerank --ks 5 10 --min-hit-rate 0.80 --min-recall-at-5 0.75

REM Compare dense, hybrid, dense_rerank, and hybrid_rerank across k=5,6,8,10 on dev
uv run python -m evaluation.evaluate_rag --env dev --variant combined --dataset ..\evaluation\rag_eval_v3.jsonl --split dev --compare-retrieval-modes --candidate-k 30 --ks 5 6 8 10 --mode retrieval

REM Full end-to-end sealed_test_v3 run on prod winner with calibrated qwen/qwen3.8-27b judge
uv run python -m evaluation.evaluate_rag --env prod --variant combined --dataset ..\evaluation\rag_eval_v3.jsonl --split sealed_test_v3 --retrieval-mode hybrid_rerank --candidate-k 30 --k 8 --ks 5 8 10 --mode full --judge --judge-model qwen/qwen3.8-27b
```

### Frontend (`frontend/`)
```bat
cd /d "C:\Users\Thirumaran V\incantum_ai_rag\frontend"
npm test
npx tsc --noEmit
npm run lint
npm run build
```
