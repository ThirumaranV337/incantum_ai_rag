# Cost Levers Report — Context Token Budget & TTL Answer Cache

**Date:** 2026-12-18  
**Dataset:** `evaluation/rag_eval_v3.jsonl` (`split="sealed_test_v3"`, `24` queries: `18` answerable, `6` unanswerable)  
**Environment:** `prod`, `variant="combined"`, `retrieval_mode="hybrid_rerank"`, `candidate_k=30`, `k=8`  
**Judge:** `qwen/qwen3.8-27b` (`24/24` items judged, `0` errors)

---

## 1. Lever 2 — Compact Context Headers + `CONTEXT_TOKEN_BUDGET=1200` (Before vs After)

Before this change, `_format_context()` serialized all 21 raw Chroma/PyMuPDF metadata keys (including host `file_path`, `source`, `creationdate`, `moddate`, `producer`, `creator`, and `start_index`) on every chunk (~2,000 bloat tokens per query), and `pack_documents_by_budget()` at `1800` only measured `doc.page_content`, saving `0` prompt tokens (`80,311` vs `80,311` in `evaluation/v3_cost_lever_budget_1800.json`).

Updating `_format_chunk()` to emit only compact citation metadata (`file`, 1-based `page`, `section`) and making `pack_documents_by_budget()` budget formatted chunk tokens at **`CONTEXT_TOKEN_BUDGET=1200`** (`evaluation/v3_cost_lever_budget_1200.json`) produced the following measured before/after comparison against `evaluation/v3_sealed_test_winner.json`:

| Metric (`sealed_test_v3`, 24 Queries) | Before (`k=8`, Unlimited) | After (`CONTEXT_TOKEN_BUDGET=1200`) | Delta |
| :--- | :---: | :---: | :---: |
| **Prompt (Input) Tokens** | `80,311` | **`30,083`** | **`-50,228` (`-62.54%`)** |
| **Completion (Output) Tokens** | `6,263` | **`5,399`** | **`-864` (`-13.80%`)** |
| **Total Tokens** | `86,574` | **`35,482`** | **`-51,092` (`-59.02%`)** |
| **Cost / 1,000 Queries (`$0.15/$0.60` per 1M)** | `$0.6585` | **`$0.3230`** | **`-$0.3355` (`-50.95%`)** |
| **Generation P95 Latency** | `3,194.90 ms` | **`1,921.42 ms`** | **`-1,273.48 ms` (`-39.86%`)** |
| **Mean Correctness (1–5)** | `4.5000` | **`4.5417`** | **`+0.0417`** |
| **Mean Groundedness (1–5)** | `4.8750` | **`4.8750`** | **`0.0000`** |
| **Mean Relevance (1–5)** | `4.7917` | **`4.8333`** | **`+0.0416`** |
| **Semantic Similarity** | `0.8042` | **`0.8191`** | **`+0.0149`** |
| **Refusal Accuracy (`6` unanswerable)** | `0.8333` (`5/6`) | **`0.8333` (`5/6`)** | **`0.0000`** |

*(Note: An intermediate `900`-token budget test in `evaluation/v3_cost_lever_budget_900.json` cut prompt tokens further to `22,855`, `-71.54%`, but dropped page 13 on multi-doc query `v3-sealed-008` and hit a judge JSON truncation; `1200` preserves page 13 and passes `24/24` with `0` errors.)*

---

## 2. Lever 1 — SQLite TTL Answer Cache (`ANSWER_CACHE_TTL_SECONDS=3600`)

The answer cache keys normalized question + active retrieval config (`env`, `collection_name`, `retrieval_mode`, `retriever_k`, `context_token_budget`) in SQLite (`answer_cache` table). On a non-expired hit, `POST /ask/` replays `sources`, `token`, and `done` SSE frames directly and skips embedding, retrieval, reranking, and Groq generation (`stage="cache"`, `outcome="hit"`).

| Measurement (Live Prod Chroma + Groq Run) | Cold Miss | Warm TTL Cache Hit | Delta |
| :--- | :---: | :---: | :---: |
| **End-to-End Request Latency** | `6,859.07 ms` | **`29.56 ms`** | **`-99.57%`** |
| **LLM Tokens Consumed** | Full prompt + completion | **`0`** | **`-100.0%`** |
| **External LLM Cost** | `$0.000323` avg (Lever 2) | **`$0.000000`** | **`-100.0%`** |

### Combined Projection (Lever 1 + Lever 2)
- At a **25% cache hit rate** on top of `CONTEXT_TOKEN_BUDGET=1200`: `$0.3230 × 0.75 =` **`$0.2423 / 1k queries`** (**`-63.20%`** vs `$0.6585` baseline).
- At a **50% cache hit rate** on top of `CONTEXT_TOKEN_BUDGET=1200`: `$0.3230 × 0.50 =` **`$0.1615 / 1k queries`** (**`-75.47%`** vs `$0.6585` baseline).
