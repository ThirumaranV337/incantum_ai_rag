# Per-Stage Latency & Cost Report (v1 Baseline vs Best Setup)

**Date:** 2026-12-17  
**Dataset:** `evaluation/rag_eval_v2.jsonl` (`split="sealed_test"`, `20` queries: `12` answerable, `8` unanswerable)  
**Environment:** `prod`, `variant="combined"` (`134` chunks), `k=5`  
**Models:** `sentence-transformers/all-mpnet-base-v2` (embed, CPU), Chroma + BM25 RRF (retrieve), `cross-encoder/ms-marco-MiniLM-L-12-v2` (rerank, CPU), Groq `openai/gpt-oss-120b` (generate)

---

## 1. Per-Stage Latency (`p50` and `p95` in `ms`)

> Retrieval stages (`embed`, `retrieve`, `rerank`) measured directly via `evaluate_rag` (`evaluation/stage_timing_v1_dense.json` & `evaluation/stage_timing_best_hybrid_rerank.json`); `generate` stage computed from the full 20-query `sealed_test` runs (`evaluation/v2_sealed_test_v1_baseline.json` & `evaluation/v2_sealed_test_best_winner.json`).

| Stage | v1 (`dense`, `k=5`) `p50` | v1 (`dense`, `k=5`) `p95` | Best (`hybrid_rerank`, `k=5`) `p50` | Best (`hybrid_rerank`, `k=5`) `p95` |
| :--- | :---: | :---: | :---: | :---: |
| **`embed`** (`all-mpnet-base-v2`) | `59.30 ms` | `77.41 ms` | `72.11 ms` | `90.95 ms` |
| **`retrieve`** (`Chroma` / `+ BM25 RRF`) | `6.54 ms` | `10.86 ms` | `10.98 ms` | `17.53 ms` |
| **`rerank`** (`MiniLM-L-12-v2`) | `0.00 ms` *(skipped)* | `0.00 ms` *(skipped)* | `2985.09 ms` | `3321.38 ms` |
| **`generate`** (`openai/gpt-oss-120b`) | `17181.30 ms` | `19905.98 ms` | `13898.46 ms` | `17309.40 ms` |

### Slowest Stage
- **End-to-end slowest stage:** **`generate`** (Groq API LLM inference + free-tier rate-limit backoff accounts for ~`80%+` of request wall-clock time: `p50 = 13,898.46 ms`, `p95 = 17,309.40 ms` on Best v2; `p50 = 17,181.30 ms`, `p95 = 19,905.98 ms` on v1).
- **Slowest retrieval stage:** **`rerank`** on `hybrid_rerank` (`p50 = 2,985.09 ms`, `p95 = 3,321.38 ms` on CPU), vs **`embed`** on `dense` (`p50 = 59.30 ms`, `p95 = 77.41 ms`).

---

## 2. Token Usage & Cost Breakdown (`sealed_test`, 20 Queries)

> Reference configured LLM rates in `backend/model/trace_models.py` (`estimate_llm_cost_usd`): **`$0.15` / 1M input tokens** and **`$0.60` / 1M output tokens** (configurable via `LLM_INPUT_COST_PER_1M` / `LLM_OUTPUT_COST_PER_1M`). Local CPU embedding & Cross-Encoder reranking incur **`$0.00`** external API cost.

| Metric | v1 Baseline (`dense`, `k=5`) | Best Setup (`hybrid_rerank`, `k=5`) | Delta |
| :--- | :---: | :---: | :---: |
| **Prompt (Input) Tokens (20 queries)** | `43,299` | `42,335` | `-964` |
| **Completion (Output) Tokens (20 queries)** | `3,410` | `3,529` | `+119` |
| **Total Tokens (20 queries)** | `46,709` | `45,864` | **`-845`** |
| **Mean Tokens / Query** | `2,335.45` | `2,293.20` | `-42.25` |
| **Estimated Cost / Query** | `$0.000427` | **`$0.000423`** | `-$0.000004` |
| **Estimated Cost / 1,000 Queries** | `$0.4270` | **`$0.4234`** | **`-$0.0036`** |

*(Note: Token totals reflect Stage B answer generation and exclude optional evaluation judge calls.)*

---

## 3. Retrieval & Answer Quality Trade-Off Summary

- Upgrading from **v1 (`dense`)** to **Best v2 (`hybrid_rerank`)** adds ~`3.0 s` of local CPU reranking (`p50 = 2.99 s`), while lifting `Recall@5` (`0.8750 -> 0.9583`), `Recall@10` (`0.9583 -> 1.0000`), `nDCG@5` (`0.8725 -> 0.9236`), `Correctness` (`4.70 -> 4.85`), and `Groundedness` (`4.65 -> 4.85`) and slightly lowering per-query token cost (`$0.4270 -> $0.4234` per 1,000 queries).
