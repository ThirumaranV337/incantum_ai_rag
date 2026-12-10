# RAG Evaluation Report (v2.0)

**Date:** 2026-12-10  
**Dataset:** `evaluation/rag_eval_v2.jsonl` (`version="2.0"`, 70 queries total)  
**Splits:** `dev` (50 queries: 46 answerable, 4 unanswerable) | `sealed_test` (20 queries: 12 answerable, 8 unanswerable)  
**Chunker / Index:** `combined` variant (`sentence-transformers/all-mpnet-base-v2`, `134` chunks)  
**Generation & Judge Model:** Groq `openai/gpt-oss-120b`  

---

## 1. Executive Summary: v1 Baseline vs Best Winner (`sealed_test`)

After locking the 4-mode `dev` comparison winner (**`hybrid_rerank`** with `candidate_k=30`, `top_k=5`, and `cross-encoder/ms-marco-MiniLM-L-12-v2`), we ran the one-shot end-to-end **Stage A + Stage B** evaluation on the held-out `sealed_test` split (`20` queries) comparing **v1 Baseline (`dense`, `k=5`)** against **Best Winner (`hybrid_rerank`, `candidate_k=30`, `k=5`)**:

| Metric | v1 Baseline (`dense`, `k=5`) | Best Winner (`hybrid_rerank`, `k=5`) | Delta |
| :--- | :---: | :---: | :---: |
| **Hit Rate @5** | `1.0000` | `1.0000` | `0.0000` |
| **Recall @5** | `0.8750` | `0.9583` | **`+0.0833`** |
| **Recall @10** | `0.9583` | `1.0000` | **`+0.0417`** |
| **Precision @5** | `0.2167` | `0.2500` | **`+0.0333`** |
| **Precision @10** | `0.1250` | `0.1333` | `+0.0083` |
| **nDCG @5** | `0.8725` | `0.9236` | **`+0.0511`** |
| **nDCG @10** | `0.9089` | `0.9418` | `+0.0329` |
| **MRR @5 / @10** | `0.9583` | `0.9583` | `0.0000` |
| **Mean Retrieval Latency** | `89.46 ms` | `3253.72 ms` | `+3164.26 ms` |
| **P95 Retrieval Latency** | `121.55 ms` | `3923.73 ms` | `+3802.18 ms` |
| **Mean Generation Latency** | `15814.54 ms` | `13190.64 ms` | `-2623.90 ms` |
| **P95 Generation Latency** | `19905.98 ms` | `17309.40 ms` | `-2596.58 ms` |
| **Semantic Similarity** | `0.8012` | `0.8016` | `+0.0004` |
| **Correctness (1–5)** | `4.70` | `4.85` | **`+0.15`** |
| **Groundedness (1–5)** | `4.65` | `4.85` | **`+0.20`** |
| **Relevance (1–5)** | `4.95` | `4.95` | `0.00` |
| **Unanswerable Refusal Accuracy** | `0.875` (`8/8` actual) | `0.875` (`8/8` actual) | `0.000` |
| **Answer Generation Tokens (Prompt + Completion)** | `43,299 + 3,410 = 46,709` | `42,335 + 3,529 = 45,864` | **`-845` tokens** |

---

## 2. Stage A: 4-Mode Comparison on `dev` (50 Queries)

Evaluated on `env=dev`, `variant=combined`, `candidate_k=30`, `HF_HUB_OFFLINE=1` across all 50 `dev` queries (`46` answerable, `4` unanswerable).

### 2.1 Overall Retrieval Metrics & Latency (`dev`)

| Mode | Hit@5 | Recall@5 | Precision@5 | nDCG@5 | MRR@5 | Recall@10 | Precision@10 | nDCG@10 | Mean Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | `0.9783` | `0.9094` | `0.2522` | `0.8728` | `0.8938` | `0.9457` | `0.1348` | `0.8883` | `80.00` | `105.54` |
| `hybrid` | `0.9783` | `0.9130` | `0.2565` | `0.8206` | `0.8250` | `0.9312` | `0.1326` | `0.8285` | `86.12` | `109.19` |
| `dense_rerank` | `0.9783` | `0.9457` | `0.2696` | `0.8888` | `0.8931` | `0.9638` | `0.1391` | `0.8960` | `3509.53` | `4510.02` |
| **`hybrid_rerank`** | `0.9783` | **`0.9457`** | **`0.2696`** | **`0.8905`** | `0.8931` | **`0.9710`** | **`0.1413`** | **`0.9014`** | `3308.93` | `4519.62` |

### 2.2 Per-Category Retrieval Breakdown (`dev`, Answerable Categories)

| Category (`n`) | `dense` Rec@5 / Rec@10 | `hybrid` Rec@5 / Rec@10 | `dense_rerank` Rec@5 / Rec@10 | `hybrid_rerank` Rec@5 / Rec@10 |
| :--- | :---: | :---: | :---: | :---: |
| `multi_doc_synthesis` (`8`) | `0.7083 / 0.8125` | `0.7500 / 0.8542` | `0.8750 / 0.9167` | **`0.8750 / 0.9583`** |
| `single_doc_reasoning` (`11`) | `0.9242 / 1.0000` | `0.9545 / 0.9545` | `0.9545 / 1.0000` | `0.9545 / 1.0000` |
| `single_fact` (`27`) | `0.9630 / 0.9630` | `0.9444 / 0.9444` | `0.9630 / 0.9630` | `0.9630 / 0.9630` |

**Key Takeaways on `dev`:**
- Adding the Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-12-v2`) lifts `Recall@5` from `0.9094` (`dense`) / `0.9130` (`hybrid`) to `0.9457` (`+3.6` pp over `dense`) and boosts `multi_doc_synthesis` `Recall@5` from `0.7083` to `0.8750`.
- `hybrid_rerank` edges out `dense_rerank` on `Recall@10` (`0.9710` vs `0.9638`), `nDCG@5` (`0.8905` vs `0.8888`), `nDCG@10` (`0.9014` vs `0.8960`), and `multi_doc_synthesis` `Recall@10` (`0.9583` vs `0.9167`) because BM25 recovers exact-term candidates that dense embeddings miss before reranking.

---

## 3. Sealed Test Per-Category Results (20 Queries, `env=prod`)

### 3.1 Per-Category Retrieval & Judge Metrics (`sealed_test`)

| Category (`n`) | v1 Baseline (`dense`) Rec@5 / Correctness | Best Winner (`hybrid_rerank`) Rec@5 / Correctness |
| :--- | :---: | :---: |
| `multi_doc_synthesis` (`3`) | `0.6667 / 3.3333` | **`0.8333` (`@10 = 1.0000`) / `4.0000`** |
| `single_doc_reasoning` (`2`) | `1.0000 / 4.5000` | `1.0000 / 5.0000` |
| `single_fact` (`7`) | `0.9286 / 5.0000` | **`1.0000 / 5.0000`** |
| `unanswerable` (`8`) | Correctness `5.0`, Groundedness `4.625`, Relevance `5.0` | Correctness `5.0`, Groundedness **`4.875`**, Relevance `5.0` |

### 3.2 Refusal Behavior Note
- Both runs achieved `8/8` actual refusals on the `8` unanswerable queries (`sealed-013` through `sealed-020`).
- `refusal_accuracy` reported `0.875` because `sealed-018` replied with `"does not specify"`, which satisfied the LLM judge (`5/5/5` on correctness, groundedness, and relevance) but was not matched by the legacy substring regex heuristic.

---

## 4. Latency & Cost Analysis

### 4.1 End-to-End Latency Profile (`sealed_test`)
- **Retrieval Overhead:** Local CPU Cross-Encoder inference increases retrieval latency from `89.46 ms` mean (`121.55 ms` p95) to `3253.72 ms` mean (`3923.73 ms` p95).
- **Generation Latency:** Groq API `openai/gpt-oss-120b` calls dominate end-to-end wall-clock time (`15.81 s` mean / `19.91 s` p95 on baseline vs `13.19 s` mean / `17.31 s` p95 on winner), including retry backoff under free-tier rate limits.
- **Total End-to-End Budget:** Adding ~`3.16 s` for local CPU reranking buys `+0.0833` `Recall@5` and `+0.20` Groundedness while remaining <20% of total request latency when Groq generation takes ~`13–16 s`.

### 4.2 Token Usage & Cost
- **Embedding & Cross-Encoder Cost:** `$0.00` external API cost (both `sentence-transformers/all-mpnet-base-v2` and `cross-encoder/ms-marco-MiniLM-L-12-v2` run locally on CPU).
- **LLM Answer Generation Tokens (`sealed_test`, 20 queries):**
  - **v1 Baseline (`dense`):** `43,299` prompt + `3,410` completion = **`46,709` total tokens** (`~2,335` tokens/query).
  - **Best Winner (`hybrid_rerank`):** `42,335` prompt + `3,529` completion = **`45,864` total tokens** (`~2,293` tokens/query, **`-845` fewer total tokens**).
  - *Note:* Recorded token totals cover Stage B answer generation (`evaluate_rag.py` sums `usage_metadata` from `ask_rag` calls) and exclude separate LLM-as-judge calls (`~1` judge call per query).
  - Exact USD spend depends on active Groq billing tier rates for `openai/gpt-oss-120b` (executed on free-tier quota during evaluation).

---

## 5. Remaining Failures & Root-Cause Analysis

### 5.1 `sealed_test` Failures
1. **Best Winner (`hybrid_rerank`):**
   - `sealed-011` (`multi_doc_synthesis` — maintenance window + SLA exclusion): `Recall@5 = 0.50`, `Recall@10 = 1.00`, `judge_correctness = 2`. Page 25 landed in top-5, whereas page 23 ranked in positions `6–10` because `CANDIDATE_K=30` had to satisfy two distinct sub-topics with `top_k=5`. Increasing `top_k` from `5` to `6–8` resolves multi-page synthesis bottlenecks at slight prompt token cost.
   - `sealed-018` (`unanswerable`): Grounded refusal (`"does not specify"`) scored `5/5/5` by the LLM judge, missed only by the static refusal regex list.
2. **v1 Baseline (`dense`, resolved by Best Winner):**
   - `sealed-001` (`Recall@5 = 0.50`), `sealed-012` (`Recall@5 = 0.50`, `judge = 3`), `sealed-006` (`judge = 4`), and `sealed-017` (`groundedness = 2`) all improved under `hybrid_rerank`.

### 5.2 `dev` Failures (`hybrid_rerank`, Stage A)
1. `dev-003` (`"who's the money person or cfo at incantum?"`, expected `[4]`): `Recall@5 = 0.0`, `Recall@10 = 0.0` (retrieved pages `[3, 9, 7, 3, 1, 11, 5, 21, 7, 13]`). Colloquial phrasing (`"money person"`) without the exact header/title tokens caused neither BM25 nor Cross-Encoder to surface page 4 inside top-30/top-10.
2. `dev-037` (holiday freeze + on-call schedule, expected `[8, 9, 25]`): `Recall@5 = 0.6667`, `Recall@10 = 0.6667` (one of three expected pages missed inside top-10).
3. `dev-032`, `dev-044`, `dev-047`: Achieved `Recall@10 = 1.0` with `Recall@5 < 1.0` (ranked relevant pages at `6–10`).

---

## 6. Artifacts Produced
- Versioned Dataset: `evaluation/rag_eval_v2.jsonl`
- Dataset Card: `evaluation/DATASET_CARD.md`
- Raw Dev 4-Mode Comparison: `evaluation/v2_dev_4mode_comparison.json`
- Sealed Test Outputs: `evaluation/v2_sealed_test_summary.json`, `evaluation/v2_sealed_test_v1_baseline.json`, `evaluation/v2_sealed_test_best_winner.json`
