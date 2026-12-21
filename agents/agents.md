# AGENTS.md

RAG assistant answering Incantum AI company questions strictly from retrieved documents. Full-stack local dev & containerized app (`backend/` FastAPI + `frontend/` Next.js + `evaluation/` + CI).

## Stack
- **Backend (`backend/`):** Python 3.12, FastAPI, LangChain (`langchain-openai` via Groq `openai/gpt-oss-120b`), ChromaDB (`vector_db/prod/incantum_company` in prod, `vector_db/dev/<variant>` in dev), `sentence-transformers/all-mpnet-base-v2` (embeddings, CPU), Okapi BM25 + `cross-encoder/ms-marco-MiniLM-L-12-v2` (`HybridReranker`, `CANDIDATE_K=30`, `RETRIEVER_K=8`), PyMuPDF4LLM (`combined` chunker), SQLModel/SQLite (`data/idempotency.db` / `data/dev_idempotency.db` for idempotency, `trace_spans`, `feedback_records`, `answer_cache`, `online_eval_samples`), Pydantic, `tiktoken`, `uv`.
- **Frontend (`frontend/`):** Next.js 16.5 (App Router), React 19, TypeScript, Tailwind CSS (`src/lib/chatApi.ts`, `src/components/ChatInterface.tsx`), `npm`.
- **Evaluation & Infra:** `backend/evaluation/evaluate_rag.py` (`evaluation/rag_eval_v3.jsonl`, calibrated `qwen/qwen3.8-27b` judge), `docker-compose.yml`, `.github/workflows/ci.yml`.

## Commands
- **Backend (`backend/`):**
  - `uv sync`: install backend dependencies
  - `uv add <pkg>`: add dependency (ask first)
  - `uv run uvicorn main:app --reload`: run API (`GET /`, `/ui`, `/health`, `/sources/`, `/sources/{file_name}`, `POST /ask/`, `POST /feedback/`, `GET /traces/`, `/traces/ui`, `POST /traces/score-samples`, `GET /traces/golden-candidates`)
  - `uv run python check_db.py`: verify SQLite engine and registered SQLModel tables
  - `uv run python -m unittest discover -s tests -p "test_*.py" -v`: run backend unit tests
  - `uv run python -m evaluation.evaluate_rag ...`: run retrieval gate or full judged eval
- **Frontend (`frontend/`):**
  - `npm ci` / `npm install`: install frontend dependencies (ask before adding packages)
  - `npm run dev`: run Next.js UI (`http://localhost:3000`)
  - `npm run lint`, `npx next typegen`, `npx tsc --noEmit`, `npm test`, `npm run build`
- **Containers (repo root):** `docker compose up --build`

## Rules
- `uv` only for Python (`backend/`); `npm` for `frontend/`. Type hints, async routes, Pydantic/SQLModel schemas (`model/`), routers (`routes/`), ingestion & retrieval (`rag_components/`), logging/errors (`logger/`, `exception/`), specs (`specs/`).
- No hardcoded keys, URLs, or absolute paths (use `BASE_DIR`-relative paths in `config.py`, `main.py`, and `database.py`). Config from env (`.env`, `.env.dev`, `.env.prod`: `GROQ_API`, `GROQ_BASE_URL`, `APP_ENV`, `RETRIEVAL_MODE`, `RETRIEVER_K`, `ANSWER_CACHE_*`, `CONTEXT_TOKEN_BUDGET`, `ONLINE_EVAL_SAMPLE_RATE`, `ALERT_*`). Never print, log, or commit `.env` or secrets.
- Scrub secrets, host paths, and PII (`redact_text`, `scrub_pii` in `logger/logger.py`) before writing JSON logs, trace spans, cache/feedback records, or online-eval/golden-candidate exports.
- Chroma: production persist dir `vector_db/prod/incantum_company`, collection `incantum_company`, source `knowledge/Incantum_AI_Synthetic_RAG_Dataset.pdf` (`chunk_size=1000`, `chunk_overlap=150`, `CHUNKER_VARIANT=combined`, `RETRIEVAL_MODE=hybrid_rerank`, `CANDIDATE_K=30`, `RETRIEVER_K=8`, `app.state.vectorstore` and `app.state.reranker` loaded in `main.py` lifespan). Use the existing production collection; never reset or delete it. Do not change `sentence-transformers/all-mpnet-base-v2`.
- Answer only from retrieved context; say so if not found. Never invent company facts.
- Never run `git commit`, `push`, or `pull`. Read-only git is fine.
- Update `README.md` whenever major changes happen (architecture, environments, retrieval/reranking pipeline, observability/cost levers, API endpoints, or commands).
- Verify every code change by running it, and report what was run. See `review.md`.
- Read only the project `specs/` files; do not modify them.
