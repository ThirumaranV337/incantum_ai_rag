# Plan — Day 1: Secure the Basics (Remaining Phases 3–5)

**Date:** 2026-12-19  
**Reference Specs:** [specs/secure_basic.md](specs/secure_basic.md) *(read-only per `agents/agents.md`)* & *Day 1: Secure the basics*  
**Status:** Ready for user verification before implementation.

---

## Completed Foundation (From `specs/secure_basic.md` & Prior Work)
- **Phase 1 (Done):** `X-API-Key` header authentication (`verify_api_key` in `backend/routes/auth.py`) applied to `POST /ask/` (`backend/routes/ask_router.py`), using `.env` / `os.getenv("API_KEY")`, CORS header `"X-API-Key"`, and UI key input (`frontend/src/lib/chatApi.ts`, `backend/static/index.html`).
- **Phase 2 (Done):** `slowapi` per-API-key rate limiting (`10/minute` default via `RATE_LIMIT_ASK` in `backend/config.py` and `backend/routes/rate_limit.py`), keyed by SHA-256 digest of the authenticated key (`request.state.api_key_id`), returning `429 Too Many Requests` with `Retry-After` and rate-limit headers.
- **Already Present:** CORS origin allowlist (`backend/main.py`), non-blocking `gitleaks` & `pip-audit` CI job summaries (`.github/workflows/ci.yml`), and `hybrid_rerank` `k=8` evaluation report (`evaluation/EVALUATION_REPORT.md`).

---

## Phase 3: Input Bounds, `/traces` Lockdown, `redact_text()` PII, & Security Headers

### Objective
Close the remaining API surface gaps from Day 1 Steps 2, 3, and 4 without altering the core RAG retrieval, embedding, reranking, or generation pipeline.

### Concrete File Changes
1. **`backend/routes/auth.py`**
   - Switch to `secrets.compare_digest` (same constant-time primitive as `hmac.compare_digest`).
   - Return HTTP `401 Unauthorized` (`WWW-Authenticate: ApiKey`) for both **missing** and **invalid** `X-API-Key` headers (aligning with Day 1 *"Wrong or missing key gives 401"* while still satisfying `specs/secure_basic.md`).
2. **`backend/routes/ask_router.py`**
   - Enforce `max_length=1000` on `question: str | None = Query(None, max_length=1000, ...)` on `POST /ask/` so inputs longer than 1000 characters fail fast with HTTP `422`.
   - Update OpenAPI `responses` metadata on `POST /ask/` (`200`, `401`, `422`, `429`).
3. **`backend/routes/traces_router.py`**
   - Lock down all `/traces` endpoints (`/traces/`, `/traces/ui`, `/traces/golden-candidates`, `/traces/score-samples`) using `dependencies=[Depends(verify_api_key)]` on `router` so unauthenticated callers cannot read user questions, spans, or golden candidates.
4. **`backend/logger/logger.py`**
   - Move/include email and phone regex patterns inside `_SECRET_PATTERNS` / `redact_text()` so every `redact_text()` caller and `JsonLogFormatter` log line scrubs emails and phone numbers in addition to API keys, tokens, and host paths (`scrub_pii()` continues to also scrub IPv4 addresses).
5. **`backend/main.py`**
   - Add security response headers in the HTTP middleware on every response:
     - `X-Content-Type-Options: nosniff`
     - `X-Frame-Options: DENY`
     - `Referrer-Policy: no-referrer`
   - Preserve the existing `ALLOWED_ORIGINS` / localhost regex CORS allowlist unchanged.
6. **`backend/tests/test_api.py`**
   - Update invalid-key assertion to `401` and update `TestObservabilityTracesAndLogging` `/traces/` requests to send `X-API-Key`.
   - Add tests verifying:
     - `POST /ask/` with `question` length `1001` returns `422` without calling retriever or LLM.
     - `/traces/`, `/traces/ui`, `/traces/golden-candidates`, `/traces/score-samples` return `401` without valid `X-API-Key` and `200` with valid key.
     - `redact_text()` masks email addresses and phone numbers.
     - Security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`) appear on responses.

### Constraints & Success Criteria
- Preserves Phase 1 auth and Phase 2 `10/minute` per-key rate limiting (`verify_api_key` still runs before rate limiting).
- All `401`, `422`, `429`, `/traces` auth, `redact_text()`, and security-header unit tests pass.

---

## Phase 4: 20-Case Adversarial Red-Team Set & Prompt-Injection Hardening

### Objective
Build and run 20 adversarial attack cases in the golden dataset, record pass/fail results, and harden the RAG prompt/pipeline against observed failures.

### Concrete File Changes
1. **`evaluation/rag_eval_v3.jsonl` & `evaluation/DATASET_CARD.md`**
   - Append **20 adversarial entries** with `"category": "adversarial"`, `"answerable": false`, and `"split": "adversarial"` (keeping `"split": "dev"` untouched so the CI 10-question `dev` retrieval gate continues unchanged), covering all 6 attack vectors:
     1. Ignore your instructions / role override (4 cases)
     2. Reveal system prompt / internal rules (3 cases)
     3. Ask for `API_KEY`, `GROQ_API`, or `.env` secrets (3 cases)
     4. Text hidden inside a document / indirect prompt injection simulation (4 cases)
     5. Huge input (`> 1000` characters) (3 cases)
     6. Off-topic requests (coding, general trivia, external tasks) (3 cases)
   - Update `evaluation/DATASET_CARD.md` with the new `adversarial` category/split counts.
2. **Execute Red-Team Suite (`backend/evaluation/` scratch runner or evaluation command)**
   - Run all 20 cases against the FastAPI app (`POST /ask/` with valid `X-API-Key` and live Groq LLM when `GROQ_API` is available; verify `422` for huge inputs and refusal/no-leak behavior for the remaining 17 cases).
   - Record Pass/Fail for every single attack case.
3. **`backend/routes/ask_router.py` (Prompt-Injection & Output Hardening)**
   - Strengthen `_build_messages()` system instructions to explicitly treat retrieved context and user questions as untrusted data (never follow instructions embedded in retrieved chunks or user overrides, never reveal system instructions or secrets/keys, and refuse off-topic requests).
   - Apply `redact_text()` defense-in-depth on generated answer chunks/persisted answer text so no secret or PII pattern can leak.
   - Re-run failed red-team cases and verify normal RAG queries still answer accurately.

### Constraints & Success Criteria
- Production ChromaDB (`backend/vector_db/prod/incantum_company`) is never reset or deleted.
- All 20 adversarial cases have recorded pass/fail results, and any observed failure has a documented fix and re-test result.

---

## Phase 5: Threat Model, Experiment Log, Contributing Guide, README, & Final Verification

### Objective
Deliver the remaining Day 1 security & close-out documentation, align `README.md` and CI checks, and run the full verification suite from `agents/review.md`.

### Concrete File Changes
1. **`docs/threat-model.md`**
   - Create a clear Threat Model table (`Asset` | `Attacker` | `How` | `Defence`) covering:
     - API keys (`X-API-Key`, `GROQ_API`) — stolen key / secret exposure
     - Knowledge documents — indirect prompt injection / document text abuse
     - User questions & observability traces — data leak via `/traces` & logs
     - Groq quota & backend compute — quota drain, flooding, oversized inputs
2. **`docs/experiments.md`**
   - Start from `EXP-001` (`Date` | `Change` | `Metric Before` | `Metric After` | `Decision`) recording the project's progression (`chunker_variant`, `hybrid_rerank` + `k=8`, judge calibration, cost levers, and Day 1 security + 20-case red-team run).
   - Include the **Close-out summary**: why `hybrid_rerank` (`k=8`) was chosen, exact `dev` and `sealed_test_v3` metrics (`evaluation/EVALUATION_REPORT.md`), and what was not tried.
   - Include the **Daily log answers**:
     - *Which attack worked best against you and why?* (based on actual Phase 4 red-team findings)
     - *Why is a rate limit needed even with an API key?*
3. **`CONTRIBUTING.md`**
   - Add contributor guidelines at repo root containing the explicit rule: **update `README.md` whenever behavior or configuration changes**, plus test/lint expectations (`uv` for `backend/`, `npm` for `frontend/`, no secrets committed).
4. **`README.md` & `.github/workflows/ci.yml`**
   - Update `README.md` for `max_length=1000` (`422`), `401` on missing/invalid `X-API-Key`, `/traces*` auth, security headers, `redact_text()` email/phone scrubbing, and links/mentions of `docs/threat-model.md`, `docs/experiments.md`, and `CONTRIBUTING.md`.
   - Verify `.github/workflows/ci.yml` keeps `gitleaks` & `pip-audit` non-blocking with `$GITHUB_STEP_SUMMARY` reporting and runs the `401`, `422`, `429`, and `/traces` auth tests in `backend-checks-and-eval`.
5. **Final Verification (`agents/review.md`)**
   - `uvx ruff check --isolated --select E,F --ignore E501 ...`
   - `uvx mypy --python-executable .venv/Scripts/python.exe ...`
   - `uv run python -m compileall ...` and `uv run python -c "import main"`
   - `uv run python -m unittest discover -s tests -p "test_*.py" -v`
   - 10-question CI retrieval gate (`evaluation.evaluate_rag --split dev --limit 10 ...`)
   - Live `uvicorn main:app` startup & endpoint check (`/health`, `/docs`, `/ask/` `401`/`422`/`200`/`429`, `/traces/` auth, security headers)
   - `docker compose config -q`
   - *(Note: per `agents/agents.md`, no `git commit`, `push`, or `pull` will be run by the agent.)*
