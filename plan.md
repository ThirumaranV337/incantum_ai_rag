# Plan: `dev`/`prod` Environments, Configurable Chunker Variants, Bug Fixes & Retrieval Metrics (`Precision@k`, `nDCG@k`, `Recall@5`, `Recall@10`)

## 0. Pre-Task Baseline Re-runs & Collected Logs (Completed)

Before planning or modifying code, yesterday's updates (`Source API` + `Evaluation` + `Frontend`) were re-run **3 consecutive times** to verify repeatability and collect fresh logs:

- **Backend re-runs (3/3 passed):**
  - `unittest discover -s tests -v`: `26` tests passed in each run (`0.415s`, `0.419s`, `0.386s`).
  - Live read-only ChromaDB Source API check (`GET /sources/` -> `200`, `134` chunks; `GET /sources/Incantum_AI_Synthetic_RAG_Dataset.pdf?page=1&limit=2` -> `200`, `total_chunks=4`) passed in all 3 runs.
- **Frontend re-runs (3/3 passed):**
  - `npm test` (`node --test tests/chatApi.test.ts`): `11/11` tests passed in all 3 runs (`170.7ms`, `190.1ms`, `225.0ms`).
- **Collected log files (`backend/logs/`):**
  - Yesterday (`2026-12-07`): `15` non-empty log directories under `backend/logs/12_07_2026_*` (including manual `/sources/` requests in `12_07_2026_11_23_30.log` and test/Groq logs in `12_07_2026_13_53_53.log`, `12_07_2026_13_54_27.log`).
  - Today's 3 baseline re-runs (`2026-12-08`):
    - Run 1: `backend/logs/12_08_2026_14_26_51.log/12_08_2026_14_26_51.log` (`21,139` bytes) & `backend/logs/12_08_2026_14_26_59.log/12_08_2026_14_26_59.log` (`1,343` bytes)
    - Run 2: `backend/logs/12_08_2026_14_27_04.log/12_08_2026_14_27_04.log` (`21,138` bytes) & `backend/logs/12_08_2026_14_27_11.log/12_08_2026_14_27_11.log` (`1,343` bytes)
    - Run 3: `backend/logs/12_08_2026_14_27_15.log/12_08_2026_14_27_15.log` (`21,138` bytes) & `backend/logs/12_08_2026_14_27_21.log/12_08_2026_14_27_21.log` (`1,343` bytes)

---

## 1. Environment Separation (`dev` and `prod`)

Create a clean environment configuration layer so experimentation in `dev` is isolated from `prod` storage and settings.

- **New module `backend/config.py`:**
  - Define `AppEnv = Literal["dev", "prod"]` read from `APP_ENV` (defaulting to `"dev"` unless `APP_ENV=prod` is set, with optional `.env.dev` / `.env.prod` override support loaded after `.env` without ever committing secrets).
  - Define `AppSettings` (Pydantic `BaseModel` or `@dataclass`):
    - `env`: `"dev"` | `"prod"`
    - `chunker_variant`: `"recursive_only"` | `"header_only"` | `"combined"` (from `CHUNKER_VARIANT`)
    - `chunk_size`: `int` (from `CHUNK_SIZE`, default `1000`)
    - `chunk_overlap`: `int` (from `CHUNK_OVERLAP`, default `150`)
    - `retriever_k`: `int` (from `RETRIEVER_K`, default `4` or `5` after `prod` promotion)
    - `embedding_model`: `"sentence-transformers/all-mpnet-base-v2"` (unchanged across all variants)
    - `vector_db_path`: `Path`
      - In `dev`: `BASE_DIR / "vector_db" / "dev" / <chunker_variant>` (each variant gets its own isolated directory)
      - In `prod`: `BASE_DIR / "vector_db" / "incantum_company"` (or `VECTOR_DB_PATH` env override; never modified by `dev` runs)
    - `collection_name`: `str`
      - In `dev`: `f"incantum_company_dev_{chunker_variant}"`
      - In `prod`: `"incantum_company"` (or `COLLECTION_NAME` env override)
    - `database_url`: `dev` defaults to `sqlite:///data/dev_idempotency.db`; `prod` defaults to `sqlite:///data/idempotency.db` (overridable by `DATABASE_URL`).
    - `rebuild_on_mismatch`: `False` by default in `prod` (strict safety); configurable in `dev` CLI/ingestion.
- **Wire into existing modules:**
  - `backend/main.py`: Load `settings = get_settings()`, store `app.state.settings = settings`, pass `settings.chunker_variant`, `settings.chunk_size`, `settings.chunk_overlap`, `settings.vector_db_path`, `settings.collection_name` into `DocumentIngestion` / `load_or_create_vector_database`.
  - `backend/routes/ask_router.py`: Read `retriever_k` from `request.app.state.settings.retriever_k` (falling back to `4` if unset for unit test doubles).
  - `backend/routes/sources_router.py`: Use active collection name from `app.state.vectorstore` / `app.state.settings`.
  - `backend/database.py`: Support environment-aware default SQLite DB path while preserving `DATABASE_URL` precedence.

---

## 2. Three Configurable Chunker Variants (`backend/rag_components/data_ingestion.py`)

Refactor `DocumentIngestion` so `chunker_variant` is an explicit, configurable parameter (`ChunkerVariant = Literal["recursive_only", "header_only", "combined"]`), keeping `sentence-transformers/all-mpnet-base-v2` identical across all three so chunking is isolated as the experimental variable:

1. **`recursive_only`**
   - **Behavior:** Skips `MarkdownHeaderTextSplitter` completely; runs `RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True, separators=["\n\n", "\n", ". ", " ", ""])` directly on the loaded page `Document` objects.
   - **Goal:** Tests pure fixed-window recursive splitting without heading-boundary splits.
2. **`header_only`**
   - **Behavior:** Runs `MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "Header 1"), ("##", "Header 2"), ("###", "Header 3")], strip_headers=False)` on each loaded page `Document`, restores original page/file metadata (`source`, `file_name`, `file_type`, `page`, `total_pages`, `title`), and skips `RecursiveCharacterTextSplitter`.
   - **Goal:** Tests pure structural Markdown section chunks without arbitrary character-length slicing.
3. **`combined`**
   - **Behavior:** Two-stage pipeline — first splits by Markdown headings (`MarkdownHeaderTextSplitter`), restores page/file metadata, and then applies `RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True)`.
   - **Goal:** Preserves heading context in metadata while enforcing bounded chunk sizes.

All three variants filter out empty/whitespace-only chunks and generate deterministic SHA-256 chunk IDs (including `chunker_variant` and `chunk_index` / `start_index` so collisions cannot occur).

---

## 3. Bug Fix 1 — `load_or_create_vector_database` Silent Index Reuse (`backend/rag_components/data_ingestion.py`)

- **Problem:** `load_or_create_vector_database` currently checks only `vector_path.exists() and any(vector_path.iterdir())` and `count > 0`. If `chunk_size`, `chunk_overlap`, or `chunker_variant` changes, it silently loads the stale index without rebuilding or warning.
- **Fix:**
  1. **Persist chunking config in Chroma collection metadata** whenever a collection is created (`collection_metadata` passed to `Chroma(...)`):
     ```python
     {
         "chunker_variant": self.chunker_variant,
         "chunk_size": self.chunk_size,
         "chunk_overlap": self.chunk_overlap,
         "embedding_model": self.embedding_model,
         "headers_to_split_on": self.headers_signature,  # e.g. "#;##;###" or "none"
     }
     ```
  2. **Verify metadata on load** inside `load_or_create_vector_database(..., rebuild_on_mismatch: bool = False)`:
     - Read `existing_meta = vectorstore._collection.metadata or {}`.
     - Compare all 5 chunking/embedding keys against `self.expected_collection_metadata()`.
     - **If matched (`count > 0`):** log verified metadata and return `vectorstore`.
     - **If missing or mismatched:**
       - When `rebuild_on_mismatch=False` (default, and mandatory in `prod`): raise a clear `ValueError` detailing expected vs. stored metadata so stale indexes are never silently reused.
       - When `rebuild_on_mismatch=True` (explicit `dev` experiment rebuilds): delete the mismatched collection and re-run `pdf_to_vector_database(...)` in that variant's isolated `dev` directory with fresh metadata.

---

## 4. Retrieval Metrics Upgrade (`Precision@k`, `nDCG@k`, `Recall@5`, `Recall@10` & Duplicate Rule)

Update `backend/model/eval_models.py` and `backend/evaluation/evaluate_rag.py`:

### Duplicate-Page Rule for `Precision@k` and `nDCG@k`
Because Chroma retrieves `k` **chunks**, multiple chunks in top-`k` frequently come from the **same** PDF page (e.g. `retrieved_pages = [8, 8, 19, 25]`). Without a deduplication rule, multiple chunks from one relevant page would inflate `Precision@k` and `nDCG@k`.

- **Rule (First-Occurrence Page Credit in Rank Order):**
  - Walk `retrieved_pages[:k]` in rank order `i = 1 .. k` and maintain `seen_relevant_pages: set[int]`.
  - A chunk at rank `i` from `page_i` gets binary relevance `rel_i = 1` **only if** `page_i in expected_pages` **and** `page_i not in seen_relevant_pages` (and then `page_i` is added to `seen_relevant_pages`).
  - Any subsequent duplicate chunk from an already-credited page receives `rel_i = 0` (zero precision and zero DCG gain).
- **Formulas:**
  - **`Precision@k`:**
    $$\text{Precision@}k = \frac{|\text{set}(\text{retrieved\_pages}[:k]) \cap \text{set}(\text{expected\_pages})|}{k}$$
    *(Each unique relevant page counts at most once in the numerator; denominator stays `k` so redundant duplicate chunks lower precision rather than inflating it.)*
  - **`nDCG@k`:**
    $$\text{DCG@}k = \sum_{i=1}^{\min(k, |\text{retrieved\_pages}|)} \frac{\text{rel}_i}{\log_2(i + 1)}, \qquad \text{IDCG@}k = \sum_{i=1}^{\min(k, |\text{expected\_pages}|)} \frac{1}{\log_2(i + 1)}, \qquad \text{nDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}$$
    *(For empty `expected_pages`, return `None` on unanswerable items or `1.0` if applicable; if `IDCG@k == 0`, return `0.0`.)*
  - **`Recall@k`:**
    $$\text{Recall@}k = \frac{|\text{set}(\text{retrieved\_pages}[:k]) \cap \text{set}(\text{expected\_pages})|}{|\text{expected\_pages}|}$$

### Reporting `Recall@5` and `Recall@10` (Multi-`k` Pass)
- Retrieve `max_k = max(ks)` (default `ks = [5, 10]`) chunks once per query and slice `retrieved_pages[:5]` and `retrieved_pages[:10]` to compute `@5` and `@10` metrics in one pass:
  - Report `recall@5`, `precision@5`, `ndcg@5`, `hit_rate@5`, `mrr@5`
  - Report `recall@10`, `precision@10`, `ndcg@10`, `hit_rate@10`, `mrr@10`
- Store per-`k` breakdowns cleanly in `EvalItemResult.metrics_by_k` and `EvalSummary.metrics_by_k` (while keeping top-level summary fields for backwards compatibility).

---

## 5. Bug Fix 2 — Hardcoded `DEFAULT_VECTOR_DB_PATH` & `DEFAULT_COLLECTION_NAME` (`backend/evaluation/evaluate_rag.py`)

- **Problem:** `evaluate_rag.py` currently hardcodes `DEFAULT_VECTOR_DB_PATH` and `DEFAULT_COLLECTION_NAME` inside `run_evaluation()`, so it can only ever evaluate `backend/vector_db/incantum_company` / `incantum_company`.
- **Fix:**
  - Parameterize `run_evaluation(...)` with `vector_db_path: Path | None = None`, `collection_name: str | None = None`, `env: AppEnv = "dev"`, `variant: ChunkerVariant | None = None`, and `ks: list[int] = [5, 10]`.
  - Resolve defaults via `get_settings(env=..., chunker_variant=...)` when explicit paths are not passed.
  - Add CLI flags:
    - `--env dev|prod`
    - `--variant recursive_only|header_only|combined`
    - `--vector-db-path <path>` and `--collection-name <name>` (explicit overrides)
    - `--ks 5 10` (multi-`k` evaluation)
    - `--compare-variants` (builds/loads all 3 `dev` variants and evaluates them side-by-side on `--split train`, printing a comparison summary and identifying the winner)
  - Record `env`, `variant`, `vector_db_path`, `collection`, and `collection_metadata` inside `EvalReport`.

---

## 6. Execution Workflow (`dev` Experimentation -> Winner Selection -> `prod` Promotion)

Once this plan is approved:

1. **Implement config, chunker variants, and both bug fixes** (`backend/config.py`, `backend/rag_components/data_ingestion.py`, `backend/main.py`, `backend/routes/ask_router.py`, `backend/routes/sources_router.py`, `backend/database.py`, `backend/model/eval_models.py`, `backend/evaluation/evaluate_rag.py`).
2. **Add comprehensive unit tests:**
   - `backend/tests/test_ingestion.py`: Test `recursive_only`, `header_only`, `combined` chunkers, collection metadata persistence, and `load_or_create_vector_database` mismatch error + `rebuild_on_mismatch=True`.
   - `backend/tests/test_eval.py`: Test duplicate-page rule in `Precision@k` and `nDCG@k`, `Recall@5` & `Recall@10` multi-`k` reporting, and custom `vector_db_path` / `collection_name` loading.
   - `backend/tests/test_api.py`: Verify `APP_ENV=dev` vs `APP_ENV=prod` wiring and `RETRIEVER_K`.
3. **Run `dev` chunker comparison on `train` (80%, 40 questions):**
   - Ingest `backend/knowledge/Incantum_AI_Synthetic_RAG_Dataset.pdf` into the 3 isolated `dev` directories:
     - `backend/vector_db/dev/recursive_only` (`incantum_company_dev_recursive_only`)
     - `backend/vector_db/dev/header_only` (`incantum_company_dev_header_only`)
     - `backend/vector_db/dev/combined` (`incantum_company_dev_combined`)
   - Evaluate all 3 variants on `--split train --ks 5 10` (plus Stage B LLM-as-a-judge if close).
4. **Select the winning variant & promote to `prod`:**
   - Rank variants on `train` using `Recall@5`, `nDCG@5`, `Recall@10`, `Precision@5`, and `nDCG@10`.
   - Configure `prod` defaults (`CHUNKER_VARIANT=<winner>`, `RETRIEVER_K=5` or best `k`).
   - *(Note on existing `backend/vector_db/incantum_company`: per `agents/agents.md`, the existing `incantum_company` directory will remain untouched unless you explicitly approve rebuilding/updating it with the winning `dev` chunker, or we can place the promoted `prod` index in `backend/vector_db/prod/incantum_company`.)*
5. **Final held-out verification & Review:**
   - Evaluate the promoted `prod` winner on the held-out `test` (20%, 10 questions) split (`Recall@5`, `Recall@10`, `Precision@k`, `nDCG@k`, plus Stage B judge).
   - Run all backend & frontend checks and document everything in `Review/review5.md`.
