# review.md

Run after every code change. Report exactly what was run and the result. Never claim success without running it.

## 1. Verify
1. **Backend syntax, lint, typecheck & DB (`backend/`):**
   - Lint: `uvx ruff check --isolated --select E,F --ignore E501 config.py main.py database.py routes model rag_components logger exception evaluation tests`
   - Typecheck: `uvx mypy --python-executable .venv/Scripts/python.exe --explicit-package-bases --ignore-missing-imports config.py main.py database.py routes model rag_components logger exception evaluation`
   - Syntax/import: `uv run python -m compileall config.py main.py database.py routes model rag_components logger exception evaluation tests` and `uv run python -c "import main"`
   - SQLite schema (when models/DB change): `uv run python check_db.py`
2. **Backend unit tests (`backend/`):** `uv run python -m unittest discover -s tests -p "test_*.py" -v`
3. **Frontend checks (`frontend/`, when frontend changes):**
   - `npm run lint`, `npx next typegen`, `npx tsc --noEmit`, `npm test`, and `npm run build`
4. **Startup & endpoints (when server/routes/UI change):**
   - `uv run uvicorn main:app` starts with no errors (`app.state.vectorstore` and `app.state.reranker` initialized).
   - Exercise each affected route (`GET /`, `/ui`, `/health`, `/sources/`, `POST /ask/`, `POST /feedback/`, `GET /traces/`, `/traces/ui`, `POST /traces/score-samples`, `GET /traces/golden-candidates`, `/docs`); verify status codes, SSE frames (`sources`, `token`, `done`, `error`), `X-Request-ID`, and schemas (`model/`).
5. **RAG, cost levers & eval gate:**
   - For retrieval/RAG changes, run a real query against `incantum_company` (`RETRIEVAL_MODE=hybrid_rerank`, `CANDIDATE_K=30`, `RETRIEVER_K=8`, `CONTEXT_TOKEN_BUDGET`) and confirm retrieved chunks are relevant, answers are grounded, and unanswerable questions clearly refuse instead of inventing facts (when LLM generation is enabled).
   - Run the retrieval CI gate (`uv run python -m evaluation.evaluate_rag --dataset ..\evaluation\rag_eval_v3.jsonl --split dev --limit 10 --mode retrieval --env dev --variant combined --vector-db-path ..\scratch_ci_db --rebuild --retrieval-mode hybrid_rerank --ks 5 10 --min-hit-rate 0.80 --min-recall-at-5 0.75`) or full `sealed_test_v3` eval (`--judge-model qwen/qwen3.8-27b`) when eval/retrieval/cost-lever logic changes.
6. **Observability, alerts & privacy:**
   - Verify `trace_spans`, `feedback_records`, `answer_cache`, `online_eval_samples`, threshold alert evaluation (`ALERT_*`), and that `redact_text()` / `scrub_pii()` remove secrets, host paths, and PII from logs, traces, and golden candidates.
7. **Containers (when Docker/Compose/CI files change):**
   - `docker compose config -q` (and `docker compose up --build` if Docker engine is available).

## 2. Self-review checklist
- Change is minimal; no unrelated edits; existing comments and docstrings preserved; `specs/` untouched.
- No hardcoded keys, URLs, or absolute paths (use `BASE_DIR`-relative paths or `.env`).
- No secrets or raw PII in code, `logs/`, trace spans, online eval samples, or output.
- Production Chroma data untouched (`vector_db/prod/incantum_company`, collection `incantum_company`; no reset or delete).
- Embedding model (`sentence-transformers/all-mpnet-base-v2`) and reranker default (`cross-encoder/ms-marco-MiniLM-L-12-v2`) unchanged unless approved.
- Type hints on new functions; async routes in `routes/`; Pydantic/SQLModel schemas in `model/`.
- No new dependency added to `backend/pyproject.toml` or `frontend/package.json` without approval.
- `README.md` updated when architecture, environments, endpoints, or commands change.
- No `git commit`, `push`, or `pull` performed.

## 3. Report format
- **Changed:** files and what changed
- **Ran:** commands and outcomes
- **Not verified:** anything skipped and why (e.g. missing API key, Docker offline)
