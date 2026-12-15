# Plan: Startup Index Persistence (Named Volume) & GitHub Actions CI Pipeline

## Goal
Automate Docker startup index lifecycle with persistent named volume storage and build a fast, non-LLM GitHub Actions CI pipeline covering lints, typechecks, tests, a 10-question retrieval regression gate with Job Summary reporting, and non-blocking security/dependency audits.

---

## 1. Docker & Startup Index Lifecycle (`backend/Dockerfile`, `docker-compose.yml`, `backend/config.py`, `backend/main.py`)

### Current State & Gap
- `backend/Dockerfile` already omits `COPY vector_db ./vector_db` and creates `/app/vector_db` owned by non-root `appuser` (`chown -R appuser:appuser /app/logs /app/vector_db /app/data /home/appuser/.cache`), with `backend/.dockerignore` excluding `vector_db/`.
- **Gap 1:** `docker-compose.yml` only mounts `backend_data:/app/data`; it does **not** mount a named volume at `/app/vector_db`, so rebuilt indexes are lost when the container is recreated.
- **Gap 2:** `docker-compose.yml` currently sets `REBUILD_ON_STARTUP: "true"`, which forces `load_or_create_vector_database(..., force_rebuild=True)` to delete and rebuild the index on every restart instead of creating when missing and verifying saved chunking metadata when present.

### Changes
1. **Verify `backend/Dockerfile`:** Keep `COPY vector_db` removed and preserve `mkdir -p /app/vector_db` + `chown -R appuser:appuser ... /app/vector_db ...` before `USER appuser`.
2. **Update `docker-compose.yml`:**
   - Remove `REBUILD_ON_STARTUP: "true"` (or set `REBUILD_ON_STARTUP: "false"` so `force_rebuild=False` by default).
   - Mount a named volume at `/app/vector_db`:
     - Under `services.backend.volumes`: add `backend_vector_db:/app/vector_db` alongside `backend_data:/app/data`.
     - Under top-level `volumes:`: declare `backend_vector_db:`.
3. **Verify `backend/config.py` & `backend/main.py`:**
   - Expose optional `REBUILD_ON_MISMATCH` env var in `config.py` (defaulting to `False` so saved chunking settings are strictly verified on restart when `/app/vector_db` already exists, raising loudly on mismatch unless explicitly overridden).
   - Confirm startup flow in `main.py` -> `load_or_create_vector_database(...)`:
     - **Missing/empty volume:** Builds collection from `backend/knowledge/*.pdf` and writes chunking/embedding metadata (`chunker_variant`, `chunk_size`, `chunk_overlap`, `embedding_model`, `headers_to_split_on`).
     - **Existing volume on restart:** Verifies saved metadata matches active settings and reuses the collection without re-embedding.

---

## 2. Backend & Frontend Quality Checks (Lints, Typechecks, Unit Tests)

### Frontend (`frontend/`)
Run in CI (and verify locally):
- `npm ci`
- `npm run lint` (`eslint`)
- `npx tsc --noEmit` (TypeScript typecheck)
- `npm test` (`node --test tests/chatApi.test.ts`, 11 tests)
- `npm run build` (optional production build check if fast, kept separate or after `tsc`/tests)

### Backend (`backend/`)
- Install locked environment via `uv sync --locked` (using `astral-sh/setup-uv` in CI with HuggingFace/uv cache).
- Run syntax, lint, typecheck, and unit tests without bloating `pyproject.toml` runtime dependencies:
  - **Lint:** `uvx ruff check config.py main.py database.py routes model rag_components logger exception evaluation tests`
  - **Typecheck (`tsc` equivalent):** `uvx mypy config.py main.py database.py routes model rag_components logger exception evaluation tests --ignore-missing-imports` (check locally during implementation and keep minimal/clean configuration in `pyproject.toml` `[tool.ruff]` / `[tool.mypy]` only if needed without adding dependencies)
  - **Compile & Unit Tests:**
    - `uv run python -m compileall config.py main.py database.py routes model rag_components logger exception evaluation tests`
    - `uv run python -m unittest discover -s tests -v`

---

## 3. Retrieval-Only CI Gate (`10` Questions, No LLM Calls) + Job Summary (`backend/evaluation/evaluate_rag.py`)

### Changes to `backend/evaluation/evaluate_rag.py`
Keep additions minimal (no extra helper bloat):
1. Add optional threshold & summary CLI flags to `main()` in `evaluate_rag.py`:
   - `--min-hit-rate` (e.g., `0.80` loose threshold on primary `@k` = `5`)
   - `--min-recall-at-5` (e.g., `0.75` loose threshold)
   - `--summary-file` (optional path, e.g., `$GITHUB_STEP_SUMMARY`, to append a compact Markdown table with `Hit Rate@5`, `Recall@5`, `Precision@5`, `nDCG@5`, `MRR@5`, `Recall@10`, `Mean/P95 Latency`, pass/fail thresholds, and chunking/retrieval config).
2. Exit with non-zero status (`sys.exit(1)`) **only if** observed `hit_rate@5 < --min-hit-rate` or `recall@5 < --min-recall-at-5`.

### CI Execution Command (Zero LLM Calls)
- Dataset: first 10 answerable questions (`dev-001` through `dev-010`) from `evaluation/rag_eval_v2.jsonl` (`--split dev --limit 10`).
- Build fresh index from `backend/knowledge/` PDFs into a temp path (`--vector-db-path ${{ runner.temp }}/ci_vector_db --rebuild --variant combined`), evaluate retrieval only (`--retrieval-only --retrieval-mode hybrid_rerank --ks 5 10`), enforce `--min-hit-rate 0.80 --min-recall-at-5 0.75`, and write metrics directly to `$GITHUB_STEP_SUMMARY`.
- Add unit tests in `backend/tests/test_eval.py` covering threshold pass/fail exit behavior and summary Markdown generation.

---

## 4. Non-Blocking Security & Dependency Audits

Run in CI with `continue-on-error: true` so findings are always surfaced in logs and `$GITHUB_STEP_SUMMARY`, **never blocking merges**:
1. **Secret Scan (informative only):**
   - Run `gitleaks` (or `uvx detect-secrets scan`) across the repository on PR/push history (`continue-on-error: true`) and append pass/finding count to `$GITHUB_STEP_SUMMARY`.
2. **Dependency Audit (informative only):**
   - **Backend:** Export frozen requirements (`uv export --frozen --no-hashes --no-emit-project -o /tmp/req.txt`) and run `uvx pip-audit -r /tmp/req.txt` (`continue-on-error: true`), appending vulnerability count to `$GITHUB_STEP_SUMMARY`.
   - **Frontend:** Run `npm audit --omit=dev` (or `npm audit --json`) in `frontend/` (`continue-on-error: true`), appending severity breakdown to `$GITHUB_STEP_SUMMARY`.

---

## 5. GitHub Actions Workflow & Documentation
1. **Create `.github/workflows/ci.yml`:**
   - Trigger on `push` (e.g. `main`) and `pull_request`.
   - Jobs:
     - `frontend-checks`: `npm ci`, `npm run lint`, `npx tsc --noEmit`, `npm test`.
     - `backend-checks-and-eval`: Python 3.12 + `uv sync --locked`, `ruff check`, `mypy`, `compileall`, `unittest`, and 10-question retrieval-only `evaluate_rag.py` gate posting metrics to `$GITHUB_STEP_SUMMARY` (with HuggingFace cache to keep CI fast).
     - `security-audit`: Informative-only (`continue-on-error: true`) secret scan + `pip-audit` + `npm audit` posting an informational summary table to `$GITHUB_STEP_SUMMARY`.
2. **Update `README.md` & `Review/`:**
   - Update `README.md` (per `agents/agents.md` rule) with named volume persistence (`/app/vector_db`), CI workflow stages, and commands run.
   - Verify container persistence across restart (`docker compose up -d` -> confirm build from PDF -> `docker compose restart backend` -> confirm `"Existing vector database verified"` log without rebuild), plus all lint/typecheck/unit/eval/audit commands locally.
