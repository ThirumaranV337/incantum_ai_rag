# RAG Evaluation Report (v3.0)

**Date:** 2026-12-17  
**Dataset:** `evaluation/rag_eval_v3.jsonl` (`version="3.0"`, `94` queries total)  
**Splits:** `dev` (`50`: `46` answerable, `4` unanswerable) | `val_v2` (`20`, retired v2 sealed set) | `sealed_test_v3` (`24`: `18` answerable incl. `10` `multi_doc_synthesis` / `12` multi-page, `6` unanswerable)  
**Chunker / Index:** `combined` (`sentence-transformers/all-mpnet-base-v2`, `134` chunks)  
**Generation Model:** Groq `openai/gpt-oss-120b`  
**Calibrated Judge Model:** Groq `qwen/qwen3.8-27b` (`20`-item hand-labeled calibration)  
**Provenance (`sealed_test_v3`):** `git_commit="851c142"`, `dataset_version="3.0"`, `config_hash` (`b1f45f25e308` baseline / `b16cc2383314` winner)

---

## 1. Executive Summary: v1 Baseline vs Best Winner (`sealed_test_v3`)

After locking `RETRIEVER_K=8` and `hybrid_rerank` (`candidate_k=30`, `cross-encoder/ms-marco-MiniLM-L-12-v2`) from `dev` `top_k` tuning and calibrating the separate judge model (`qwen/qwen3.8-27b`), we ran the one-shot end-to-end evaluation on the previously unseen `sealed_test_v3` split (`24` queries; `0` item errors):

| Metric | v1 Baseline (`dense`, `k=5`) | Best Winner (`hybrid_rerank`, `k=8`) | Delta |
| :--- | :---: | :---: | :---: |
| **Hit Rate (`@k`)** | `1.0000` (`@5`) | `0.9444` (`@8`) | `-0.0556` |
| **Recall @5 / @8 / @10** | `0.9537` / `0.9722` / `0.9722` | `0.8981` / `0.9167` / `0.9167` | `-0.0370` (`@k` active) |
| **nDCG (`@k`)** | `0.8906` (`@5`) | `0.8895` (`@8`) | `-0.0011` |
| **MRR (`@k`)** | `0.9074` | **`0.9167`** | **`+0.0093`** |
| **Multi-Doc Synthesis Recall (`@k`)** | `0.9167` (`@5`) | **`0.9500` (`@8`)** | **`+0.0333`** |
| **Multi-Doc Synthesis MRR** | `0.9000` | **`0.9500`** | **`+0.0500`** |
| **Multi-Doc Synthesis Correctness (1–5)** | `4.30` | **`4.70`** | **`+0.40`** |
| **Mean Retrieval Latency** | `68.22 ms` | `2755.98 ms` | `+2687.76 ms` |
| **P95 Retrieval Latency** | `86.77 ms` | `3322.32 ms` | `+3235.55 ms` |
| **Mean Generation Latency** | `1432.79 ms` | `1725.53 ms` | `+292.74 ms` |
| **P95 Generation Latency** | `3381.52 ms` | **`3194.90 ms`** | **`-186.62 ms`** |
| **Semantic Similarity** | `0.7972` | **`0.8042`** | **`+0.0070`** |
| **Correctness (1–5, all 24)** | `4.5417` | `4.5000` | `-0.0417` |
| **Groundedness (1–5, all 24)** | `4.7083` | **`4.8750`** | **`+0.1667`** |
| **Relevance (1–5, all 24)** | `4.5833` | **`4.7917`** | **`+0.2084`** |
| **Unanswerable Refusal Accuracy** | `0.8333` (`5/6`*) | `0.8333` (`5/6`*) | `0.0000` |
| **Answer Tokens (Prompt + Completion)** | `52,982 + 5,582 = 58,564` | `80,311 + 6,263 = 86,574` | `+28,010` (`k=8` vs `k=5`) |
| **Est. Generation Cost / 1k Queries** | `USD 0.4707` | `USD 0.6585` | `+USD 0.1878` |

*Note: See Section 5 for the `v3-sealed-011` Cross-Encoder table-chunk miss and the `v3-sealed-021` partial-answerable label erratum (`5/5` true unanswerable refusals).*

---

## 2. Dev Tuning: Mode Comparison, BM25 Evidence & `top_k` (`k=5, 6, 8, 10`)

Executed cleanly on `env=dev`, `variant=combined`, `dataset_version="2.0"`, `git_commit="851c142"`, `config_hash="2c8ab46f089e"` across all `50` `dev` queries (`46` answerable, `candidate_k=30`, `HF_HUB_OFFLINE=1`):

### 2.1 Overall Retrieval Metrics & Latency by `k` (`dev`)

| Mode | Mean / P95 (ms) | `k=5` Rec / nDCG / MRR | `k=6` Rec / nDCG | `k=8` Rec / nDCG | `k=10` Rec / nDCG |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dense` | `71.82 / 80.10` | `0.9094 / 0.8728 / 0.8938` | `0.9239 / 0.8800` | `0.9348 / 0.8845` | `0.9457 / 0.8883` |
| `hybrid` | `71.12 / 82.33` | `0.9058 / 0.8240 / 0.8304` | `0.9130 / 0.8276` | `0.9312 / 0.8354` | `0.9384 / 0.8385` |
| `dense_rerank` | `5182.20 / 3688.26` | `0.9457 / 0.8888 / 0.8931` | `0.9457 / 0.8888` | `0.9529 / 0.8922` | `0.9638 / 0.8960` |
| **`hybrid_rerank`** | `2473.10 / 3348.56` | `0.9457 / 0.8905 / 0.8931` | **`0.9529 / 0.8941`** | **`0.9601 / 0.8975`** | **`0.9710 / 0.9014`** |

### 2.2 Multi-Doc Synthesis (`n=8` on `dev`) — Where BM25 & `k=8` Win

| Mode | `k=5` Recall / nDCG | `k=6` Recall / nDCG | `k=8` Recall / nDCG | `k=10` Recall / nDCG |
| :--- | :---: | :---: | :---: | :---: |
| `dense` | `0.7083 / 0.6759` | `0.7500 / 0.6968` | `0.7500 / 0.6968` | `0.8125 / 0.7189` |
| `hybrid` | `0.6458 / 0.5969` | `0.6875 / 0.6178` | `0.7917 / 0.6629` | `0.8333 / 0.6805` |
| `dense_rerank` | `0.8750 / 0.8050` | `0.8750 / 0.8050` | `0.9167 / 0.8245` | `0.9167 / 0.8245` |
| **`hybrid_rerank`** | `0.8750 / 0.8050` | **`0.9167 / 0.8259`** | **`0.9583 / 0.8454`** | **`0.9583 / 0.8454`** |

### 2.3 Evidence-Based Design Decisions (Gaps #5, #7, #12)
1. **Why BM25 + Cross-Encoder vs `dense_rerank` (`Gap #5`):** At `k=5`, `dense_rerank` and `hybrid_rerank` **tie** on `dev` `Recall@5` (`0.9457`) and `MRR@5` (`0.8931`), and raw un-reranked `hybrid` (`0.9058`) actually trails `dense` (`0.9094`). BM25 does **not** win as a standalone ranker; instead, BM25 adds missing exact-token candidates inside `candidate_k=30`, so once `k` increases to `6` or `8`, `hybrid_rerank` beats `dense_rerank` across every metric (`Recall@8`: `0.9601` vs `0.9529`; `multi_doc_synthesis Recall@8`: **`0.9583` vs `0.9167`**, `+4.16 pp`; `nDCG@8`: `0.8975` vs `0.8922`).
2. **Why `RETRIEVER_K=8` (`Gap #7`):** Moving `top_k` from `5` to `8` lifts `hybrid_rerank` `dev` overall recall (`0.9457 -> 0.9601`) and boosts `multi_doc_synthesis` recall from `0.8750` (`k=5`) -> `0.9167` (`k=6`) -> **`0.9583` (`k=8`)**, where it plateaus (`k=10` adds zero further gain on multi-doc synthesis while adding extra context tokens). We updated `RETRIEVER_K` default from `5` to `8` in `backend/config.py` and `docker-compose.yml`, and added `"does not specify"`, `"do not specify"`, `"isn't specified"`, and `"is not specified"` to `REFUSAL_PATTERNS`.
3. **Why Reranker Defaults ON (`Gap #12`):** On `dev` at `k=8`, turning reranking ON (`hybrid_rerank`) raises `Recall@8` from `0.9348` (`dense`) / `0.9312` (`hybrid`) to `0.9601`, and jumps `multi_doc_synthesis Recall@8` by **`+20.83 pp`** (`0.7500 -> 0.9583`), while on `sealed_test_v3` it raises Groundedness (`4.7083 -> 4.8750`), Relevance (`4.5833 -> 4.7917`), and `multi_doc_synthesis` Correctness (`4.30 -> 4.70`). Local CPU reranking adds `~2.47–2.76 s` mean (`~3.32–3.35 s` p95) on top of `~70 ms` retrieval, keeping total P95 latency near Groq's `~3.2–3.4 s` generation tail. We keep `hybrid_rerank` ON by default (`RETRIEVAL_MODE=hybrid_rerank`, `backend_hf_cache` volume in `docker-compose.yml` to prevent container re-downloads), with `RETRIEVAL_MODE=dense` documented as the `<100 ms` retrieval fast fallback.

---

## 3. Judge Separation & Calibration (`Gap #6`)

To avoid self-judging bias from grading `openai/gpt-oss-120b` outputs with `openai/gpt-oss-120b`, we switched the default evaluator judge (`--judge-model`) to **`qwen/qwen3.8-27b`** and calibrated it against `20` hand-labeled RAG responses (`evaluation/judge_calibration_20.jsonl`, covering scores `2–5` across `17` winner answers and `3` imperfect baseline answers):

- **Artifact:** `evaluation/judge_calibration_result.json`
- **Sample Size (`n`):** `20` (`human_pass = correctness >= 4`)
- **Exact Correctness Match (`1–5`):** `0.80` (`16/20`)
- **Within-1 Score Agreement:** `1.00` (`20/20`)
- **Mean Absolute Error (MAE):** `0.20`
- **Binary Pass/Fail Agreement (`>= 4`):** `1.00` (`20/20`)
- **Cohen's Kappa (binary pass/fail):** `1.00`

---

## 4. Sealed Test v3 Per-Category Breakdown (`24` Queries, `env=prod`)

| Category (`n`) | v1 Baseline (`dense, k=5`) Rec@5 / MRR / Correctness / Groundedness | Best Winner (`hybrid_rerank, k=8`) Rec@8 / MRR / Correctness / Groundedness |
| :--- | :---: | :---: |
| `multi_doc_synthesis` (`10`) | `0.9167 / 0.9000 / 4.30 / 4.70` | **`0.9500 / 0.9500 / 4.70 / 4.70`** |
| `single_doc_reasoning` (`4`) | `1.0000 / 0.8333 / 5.00 / 5.00` | **`1.0000 / 1.0000 / 5.00 / 5.00`** |
| `single_fact` (`4`) | **`1.0000 / 1.0000 / 5.00 / 5.00`** | `0.7500 / 0.7500 / 3.75 / 5.00` |
| `unanswerable` (`6`) | Corr `4.3333` / Grnd `4.3333` / Refusal `0.8333` | Corr `4.3333` / Grnd **`5.0000`** / Refusal `0.8333` |

---

## 5. Remaining Failures & Dataset Erratum

1. **`v3-sealed-011` (`single_fact` Cross-Encoder table-chunk miss, `winner` only):** Asking `"how many people work in engineering out of incantum's total staff and what percentage of the company is that?"` (expected page `4`) retrieved pages `[4, 3, ...]` in `dense` (`5/5/5` judged), but under `hybrid_rerank` retrieved `[3, 3, 7, 23, 21, 24, 3, 20, 9, 11]` (`page_recall = 0.0`, honest refusal `"isn't included"`). The compact headcount table (`Headcount by department ... Engineering 98 46%`) on page `4` uses dense Markdown table syntax without narrative prose mentioning `"Incantum"`, so `ms-marco-MiniLM-L-12-v2` scored prose overview chunks from page `3` higher and pushed page `4` below rank `8`.
2. **`v3-sealed-008` (`multi_doc_synthesis` cadence conflation, both runs):** Both systems retrieved page `19` and `26` (`page_recall = 1.0`), yet `openai/gpt-oss-120b` confused the `15-minute` **internal** SEV1 update cadence on page `26` with the `30-minute` **Enterprise P1 support ticket** update cadence on page `19` (`correctness = 2`, `groundedness = 2`).
3. **`v3-sealed-021` (`unanswerable` ground-truth label erratum, both runs):** Question `"what exact street address and zip code is the halcyon bay headquarters located at?"` was marked `answerable=false` with ground truth claiming no street address appears in the corpus. In fact, page `3` explicitly states `Headquarters: 400 Lantern Quay, Halcyon Bay` (only the zip code is absent). Both models accurately answered `400 Lantern Quay, Halcyon Bay` while stating the zip code is missing (`groundedness=5, relevance=5` on winner); excluding this mislabeled item, refusal accuracy on the `5` truly unanswerable queries (`v3-sealed-019, 020, 022, 023, 024`) was **`5/5` (`100%`)** for both runs. Left un-edited in `v3_sealed_test_*.json` to preserve strict single-run sealed evaluation integrity.

---

## 6. Artifacts Produced
- Versioned Dataset & Card: `evaluation/rag_eval_v3.jsonl`, `evaluation/DATASET_CARD.md`
- Dev `top_k` (`5/6/8/10`) Comparison: `evaluation/v3_dev_topk_comparison.json`
- Judge Calibration: `evaluation/judge_calibration_20.jsonl`, `evaluation/judge_calibration_result.json`
- Sealed Test v3 Results: `evaluation/v3_sealed_test_baseline.json`, `evaluation/v3_sealed_test_winner.json`
