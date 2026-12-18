# Per-Stage Latency & Cost Report (v3.0 — `k=8` Winner vs v1 `k=5` Baseline)

**Date:** 2026-12-17  
**Dataset:** `evaluation/rag_eval_v3.jsonl` (`split="sealed_test_v3"`, `24` queries: `18` answerable, `6` unanswerable)  
**Environment:** `prod`, `variant="combined"` (`134` chunks)  
**Provenance:** `git_commit="851c142"`, `dataset_version="3.0"`, `config_hash` (`b1f45f25e308` baseline / `b16cc2383314` winner)  
**Models:** `sentence-transformers/all-mpnet-base-v2` (embed, CPU), Chroma + BM25 RRF (retrieve), `cross-encoder/ms-marco-MiniLM-L-12-v2` (rerank, CPU), Groq `openai/gpt-oss-120b` (generate)

---

## 1. Per-Stage Latency (`p50` and `p95` in `ms`)

> Measured across the full 24-query `sealed_test_v3` runs (`evaluation/v3_sealed_test_baseline.json` and `evaluation/v3_sealed_test_winner.json`).

| Stage | v1 (`dense`, `k=5`) `p50` | v1 (`dense`, `k=5`) `p95` | Winner (`hybrid_rerank`, `k=8`) `p50` | Winner (`hybrid_rerank`, `k=8`) `p95` |
| :--- | :---: | :---: | :---: | :---: |
| **`embed`** (`all-mpnet-base-v2`) | `52.56 ms` | `77.78 ms` | `61.56 ms` | `87.21 ms` |
| **`retrieve`** (`Chroma` / `+ BM25 RRF`) | `4.47 ms` | `9.30 ms` | `6.64 ms` | `11.37 ms` |
| **`rerank`** (`MiniLM-L-12-v2`, CPU) | `0.00 ms` *(skipped)* | `0.00 ms` *(skipped)* | `2742.97 ms` | `3206.25 ms` |
| **`generate`** (`openai/gpt-oss-120b`) | `1132.18 ms` | `3381.52 ms` | `1182.22 ms` | `3194.90 ms` |
| **Total Retrieval (`embed+retrieve+rerank`)** | `68.22 ms` *(mean)* | `86.77 ms` | `2755.98 ms` *(mean)* | `3322.32 ms` |

### Slowest Stage Analysis
- **v1 (`dense`, `k=5`) slowest stage:** **`generate`** (`p50 = 1,132.18 ms`, `p95 = 3,381.52 ms`, mean `1,432.79 ms`; local dense retrieval stays under `90 ms` at P95).
- **Winner (`hybrid_rerank`, `k=8`) slowest stage:** **`rerank`** (`p50 = 2,742.97 ms`, `p95 = 3,206.25 ms` on CPU), slightly exceeding **`generate`** at P95 (`3,194.90 ms`) and median (`1,182.22 ms`) when Groq is unthrottled. Under v2 free-tier Groq rate-limit backoffs (`sealed_test`, `20` queries), `generate` dominated (`p50 = 13,898.46 ms`, `p95 = 17,309.40 ms`).
- **Default Decision (`Gap #12`):** Reranking stays **ON** by default (`RETRIEVAL_MODE=hybrid_rerank`, `RETRIEVER_K=8`, cached in Docker via `backend_hf_cache`) because it boosts `dev` `multi_doc_synthesis Recall@8` by `+20.83 pp` (`0.7500 -> 0.9583`) and `sealed_test_v3` `Groundedness` (`4.7083 -> 4.8750`) / `multi_doc_synthesis Correctness` (`4.30 -> 4.70`). Deployments prioritizing `<100 ms` retrieval latency can switch `RETRIEVAL_MODE=dense`.

---

## 2. Token Usage & Cost Breakdown (`sealed_test_v3`, 24 Queries)

> Reference configured LLM rates in `backend/model/trace_models.py` (`estimate_llm_cost_usd`): **`$0.15` / 1M input tokens** and **`$0.60` / 1M output tokens** (configurable via `LLM_INPUT_COST_PER_1M` / `LLM_OUTPUT_COST_PER_1M`). Local CPU embedding & Cross-Encoder reranking incur **`$0.00`** external API cost.

| Metric | v1 Baseline (`dense`, `k=5`) | Winner (`hybrid_rerank`, `k=8`) | Delta |
| :--- | :---: | :---: | :---: |
| **Prompt (Input) Tokens (24 queries)** | `52,982` | `80,311` | `+27,329` (`k=8` vs `k=5`) |
| **Completion (Output) Tokens (24 queries)** | `5,582` | `6,263` | `+681` |
| **Total Tokens (24 queries)** | `58,564` | `86,574` | `+28,010` |
| **Mean Tokens / Query** | `2,440.17` | `3,607.25` | `+1,167.08` |
| **Estimated Cost / Query** | **`$0.00047069`** | `$0.00065852` | `+$0.00018783` |
| **Estimated Cost / 1,000 Queries** | **`$0.4707`** | `$0.6585` | `+$0.1878` |

*(Note: Token totals reflect Stage B answer generation and exclude separate `qwen/qwen3.8-27b` judge calls.)*

---

## 3. Historical Reference (v2 `sealed_test`, 20 Queries, `k=5`)

For comparison with pre-tuning `k=5` measurements (`evaluation/v2_sealed_test_*.json`):
- **v1 (`dense`, `k=5`):** `46,709` tokens (`2,335.45 / query`, `$0.4270 / 1k`), `embed p95 = 77.41 ms`, `retrieve p95 = 10.86 ms`.
- **v2 Winner (`hybrid_rerank`, `k=5`):** `45,864` tokens (`2,293.20 / query`, `$0.4234 / 1k`), `rerank p95 = 3,321.38 ms`.
