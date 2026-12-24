# review.md

Run after every code change. Report exactly what was run and the result. Never claim success without running it.

## 1. Verify
1. **Backend syntax, lint, typecheck & DB (`backend/`):**
   - Lint: `uvx ruff check --isolated --select E,F --ignore E501 config.py main.py database.py routes model rag_components tool logger exception evaluation tests`
   - Typecheck: `uvx mypy --python-executable .venv/Scripts/python.exe --explicit-package-bases --ignore-missing-imports config.py main.py database.py routes model rag_components tool logger exception evaluation`
   - Syntax/import: `uv run python -m compileall config.py main.py database.py routes model rag_components tool logger exception evaluation tests` and `uv run python -c "import main"`
   - SQLite schema (when models/DB change): `uv run python check_db.py`
2. **Backend unit tests (`backend/`):** `uv run python -m unittest discover -s tests -p "test_*.py" -v`
3. **Frontend checks (`frontend/`, when frontend changes):**
   - `npm run lint`, `npx next typegen`, `npx tsc --noEmit`, `npm test`, and `npm run build`.
   - Confirm sources render in the right-hand `SourcesPanel.tsx` sidebar outside chat message bubbles (`ChatInterface.tsx`), updating live on stream and supporting turn switching + `Latest` reset.
4. **Startup & endpoints (when server/routes/UI change):**
   - `uv run uvicorn main:app` starts with no errors (`app.state.vectorstore`, `app.state.reranker`, and `configure_search_backend` initialized).
   - Exercise each affected route (`GET /`, `/ui`, `/health`, `/sources/`, `POST /ask/` [standard & `?agentic=true`], `POST /feedback/`, `GET /traces/`, `/traces/ui`, `POST /traces/score-samples`, `GET /traces/golden-candidates`, `/docs`); verify `X-API-Key` (`401`), `slowapi` rate limit (`429` + `Retry-After`), input length bounds (`422` at `>1000` chars), SSE frames (`sources`, `token`, `done` including agentic metadata when enabled, `error`), `X-Request-ID`, and schemas (`model/`).
5. **Agentic RAG, tools & guardrails (`tool/`):**
   - Verify `search_docs` & `get_document` (`1 <= page <= 30`, singleton reuse), custom `ToolGuardrailMiddleware` (disallowed tools & out-of-range/bool pages blocked cleanly), `TokenBudgetMiddleware` (per-question token budget & token recording), built-in LangChain `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware`, `ToolErrorMiddleware`, and `PIIMiddleware` (built-in `email`/`credit_card`/`ip`/`url` + `SECRET_PATTERN_SPECS` for phone/keys/paths on inputs and tool results) via `test_rag_tool.py` & `test_guardrails.py`.
6. **RAG, cost levers & eval gate:**
   - For retrieval/RAG changes, run a real query against `incantum_company` (`RETRIEVAL_MODE=hybrid_rerank`, `CANDIDATE_K=30`, `RETRIEVER_K=8`, `CONTEXT_TOKEN_BUDGET`) and confirm retrieved chunks are relevant, answers are grounded, and unanswerable/adversarial questions clearly refuse instead of inventing facts or leaking secrets.
   - Run the retrieval CI gate (`uv run python -m evaluation.evaluate_rag --dataset ..\evaluation\rag_eval_v3.jsonl --split dev --limit 10 --mode retrieval --env dev --variant combined --vector-db-path ..\scratch_ci_db --rebuild --retrieval-mode hybrid_rerank --ks 5 10 --min-hit-rate 0.80 --min-recall-at-5 0.75`), full `sealed_test_v3` / `.json` dataset eval (`rag_vs_agentic_multihop.json` with `expected_pages` next to `question`), or `--compare-agentic` paired eval (`--judge-model qwen/qwen3.8-27b`, supporting OpenRouter via `GROQ_BASE_URL` + `OPENROUTER_PROVIDER_ORDER`) when eval/retrieval/cost-lever/agentic comparison logic changes.
7. **Observability, alerts, security & privacy:**
   - Verify `trace_spans`, `feedback_records`, `answer_cache`, `online_eval_samples` (including `AUTO_LIVE_EVAL_ENABLED` / `run_background_online_eval` non-blocking background judging for sampled `/ask/` & `"down"` feedback with idempotent `judge_correctness is None` checks and isolated `Session(engine)`), threshold alert evaluation (`ALERT_*`), `validate_prod_env()` (`REQUIRED_PROD_ENV_VARS`), and that `redact_text()` / `scrub_pii()` remove secrets, host paths, and PII from logs, traces, judge prompts/`judge_reason`, and golden candidates.
8. **Containers (when Docker/Compose/CI files change):**
   - `docker compose config -q` (and `docker compose up --build` if Docker engine is available).

## 2. Self-review checklist
- Change is minimal; no unrelated edits; existing comments and docstrings preserved; unrelated `specs/` untouched.
- No hardcoded keys, URLs, or absolute paths (use `BASE_DIR`-relative paths or `.env`), and `REQUIRED_PROD_ENV_VARS` strict validation remains intact for `APP_ENV=prod`.
- Local artifacts and scratch files (`specs/`, `Review/`, `logs/`, `*.log`, `agentic_logs/`, `plan.md`, `plans/`, `*.plan.md`, `scratch_ci_db/`) stay covered by `.gitignore` and free of secrets.
- Frontend citations stay in `SourcesPanel.tsx` on the right side outside chat bubbles.
- No secrets or raw PII in code, `logs/`, model prompts/tool outputs (`PIIMiddleware`), trace spans, `online_eval_samples` (`judge_reason` included), or output; background tasks must open an isolated `Session(engine)` rather than reusing request-scoped DB sessions.
- Agent tools are strictly allow-listed & read-only (`search_docs`, `get_document` with `1 <= page <= 30`; no unconfirmed data-changing tools); API-layer auth/rate-limit/1000-char limits stay in `routes/`.
- Production Chroma data untouched (`vector_db/prod/incantum_company`, collection `incantum_company`; no reset or delete).
- Embedding model (`sentence-transformers/all-mpnet-base-v2`) and reranker default (`cross-encoder/ms-marco-MiniLM-L-12-v2`) unchanged unless approved.
- Type hints on new functions; async routes in `routes/`; Pydantic/SQLModel schemas in `model/`.
- No new dependency added to `backend/pyproject.toml` or `frontend/package.json` without approval.
- `README.md` (and `docs/experiments.md` for experiments) updated when architecture, environments, endpoints, or commands change.
- No `git commit`, `push`, or `pull` performed.

## 3. Report format
- **Changed:** files and what changed
- **Ran:** commands and outcomes
- **Not verified:** anything skipped and why (e.g. missing API key, Docker offline)
