# Plan: Day 1 — Observability & Cost Control ("See Inside the System")

## Goal
Instrument `incantum_ai_rag` so every live `/ask/` request and offline evaluation run exposes per-stage timings (`embed`, `retrieve`, `rerank`, `generate`), structured JSON logs on `stdout`, persisted redacted traces with model & token counts, and a stage-level `p50`/`p95` + cost report comparing `v1 (dense)` vs `best (hybrid_rerank)`.

---

## 1. Structured JSON Logs to `stdout` (`backend/logger/logger.py`, `backend/main.py`, `backend/routes/ask_router.py`)
1. **Configure JSON formatting to `stdout` in `backend/logger/logger.py`:**
   - Emit single-line JSON logs to `sys.stdout` (while optionally keeping existing file logging or unified `StreamHandler(sys.stdout)` + `FileHandler`) with fields:
     `ts`, `level`, `logger`, `request_id`, `stage`, `duration_ms`, `outcome`, plus optional metadata (`model`, `candidates`, `kept`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `cost_usd`).
   - Add a **redaction helper** (`redact_text` / regex scrub) so API keys (`GROQ_API`, `gsk_...`, `Bearer ...`, `hf_...`, secrets) and host file paths never appear in logs, trace records, or UI screenshots.
2. **Follow one request through every stage:**
   - Request middleware in `backend/main.py` assigns `request_id` and logs request start/complete (`stage="http"`, `duration_ms`, `outcome`).
   - `/ask/` in `backend/routes/ask_router.py` logs JSON records per stage (`embed`, `retrieve`, `rerank`, `generate`) sharing the same `request_id`.

---

## 2. Pipeline Tracing (`embed`, `retrieve`, `rerank`, `generate`) + SQLite Query Page

### Backend Tracer Choice & Justification
- Because no external Langfuse or OpenTelemetry server is configured in `.env`, Docker Desktop is offline, and `agents/agents.md` avoids adding new unapproved `pyproject.toml` dependencies (avoiding SDK/server version mismatch stalls), implement the **built-in SQLite trace store & query page fallback** directly on our existing SQLModel/SQLite stack (`backend/database.py`), and document why in the daily review.

### Changes
1. **SQLite Trace Schema (`backend/model/trace_models.py`, `backend/database.py`):**
   - Define `TraceSpanRecord(SQLModel, table=True)` storing:
     `id`, `request_id` (indexed), `stage` (`embed` | `retrieve` | `rerank` | `generate`), `model`, `duration_ms`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `estimated_cost_usd`, `outcome` (`ok` | `error`), `redacted_input`, `metadata_json`, and `created_at`.
   - `init_db()` creates the table automatically alongside `IdempotencyRecord`.
2. **Per-Stage Instrumentation (`backend/rag_components/hybrid_reranker.py`, `backend/routes/ask_router.py`):**
   - Add clean stage timing helpers / return optional stage timings without breaking existing callers or unit test mocks:
     - `embed`: time `embeddings.embed_query(question)` (`model = settings.embedding_model`, falls back cleanly if a test double lacks `_embedding_function`).
     - `retrieve`: time `similarity_search_by_vector` + BM25 RRF candidate fetch (`model = "chroma+bm25_rrf"` or `"chroma_dense"`).
     - `rerank`: time `CrossEncoder.predict` (`model = settings.reranker_model`, skipped if `dense`/`hybrid`).
     - `generate`: time Groq SSE streaming (`model = GROQ_MODEL`), capture `usage_metadata` from stream chunks if present (with `tiktoken` fallback when stream chunks omit usage metadata, keeping `_create_groq_llm` constructor args untouched so `test_api.py` passes) and compute estimated USD cost.
   - Persist all 4 spans into `TraceSpanRecord` (both in live `/ask/` and mocked tests cleanly using `get_session`).
3. **Trace Query API & Small Query Page (`backend/routes/traces_router.py`, `backend/main.py`):**
   - `GET /traces/` (JSON): filter by optional `request_id` or `limit` (recent traces grouped or ordered with stage durations, models, token counts, cost, and redacted preview).
   - `GET /traces/ui` (or `/traces?format=html`): clean lightweight HTML dashboard page showing recent traces, slowest stage, per-stage latencies (`p50`/`p95`), token totals, and `request_id` filter box — safe for screenshots with zero secrets/PII exposed.

---

## 3. Per-Stage Latency & Cost Report (`backend/evaluation/evaluate_rag.py`, `evaluation/LATENCY_COST_REPORT.md`)
1. **Upgrade `evaluate_rag.py` (minimal edits):**
   - Track per-stage timings (`embed_ms`, `retrieve_ms`, `rerank_ms`, `generate_ms`) alongside existing `retrieval_latency_ms` / `generation_latency_ms` and add `_percentile(values, 0.50)` (`p50`) & `p95` per stage in `EvalSummary` (`backend/model/eval_models.py`).
   - Add per-query and per-1,000-query cost calculation from measured prompt/completion tokens (configured via CLI/env token rates, defaulting cleanly to documented Groq/OpenAI-compatible rates or explicit `$0` for local CPU embed/rerank + configurable `--input-cost-per-1m` / `--output-cost-per-1m`).
2. **Run Comparison & Save `evaluation/LATENCY_COST_REPORT.md`:**
   - Measure `p50` and `p95` per stage (`embed`, `retrieve`, `rerank`, `generate`) comparing **v1 (`dense`, `k=5`)** vs **best (`hybrid_rerank`, `k=5`)** on `rag_eval_v2.jsonl`.
   - Report cost per query and cost per `1,000` queries, and explicitly name the **slowest stage**.

---

## 4. Verification, Tests & Daily Log (`Review/2026-12-17_review9.md` + PDF)
1. **Tests:** Add unit tests in `backend/tests/` for JSON stdout log redaction, per-stage trace span persistence + `GET /traces/` query endpoint, and per-stage `p50`/`p95` + cost computation; run `ruff`, `mypy`, `compileall`, `unittest`, and live `/ask/` + `/traces/` verification.
2. **Documentation & Review:** Update `README.md` (per `agents/agents.md`), generate `Review/2026-12-17_review9.md` & `docs/2026-12-17_review9.pdf` explicitly answering the 3 daily log questions:
   - *Where does the time go?*
   - *Why is `p95` better than the average?*
   - *What must be redacted before sharing a screenshot?*

---

Please confirm if you'd like me to proceed with implementing this plan (using the built-in SQLite trace table + `/traces` query page so we don't stall or add unapproved external dependencies).
