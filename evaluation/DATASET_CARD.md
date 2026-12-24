# Incantum AI RAG Evaluation Dataset (`v3.0`)

- **File:** `evaluation/rag_eval_v3.jsonl` (supersedes `evaluation/rag_eval_v2.jsonl`, which remains preserved for reproducibility)
- **Version:** `3.0`
- **Format:** JSON Lines (`.jsonl`), one schema-validated `EvalDatasetRecord` per line
- **Source Corpus:** `backend/knowledge/Incantum_AI_Synthetic_RAG_Dataset.pdf` (30 pages, synthetic documents `INC-DOC-001` through `INC-DOC-008`)

## Split Summary

| Split | Total | Answerable | Unanswerable | Purpose |
| --- | ---: | ---: | ---: | --- |
| `dev` | `50` | `46` | `4` | Retrieval mode comparisons (`dense`, `hybrid`, `dense_rerank`, `hybrid_rerank`) and `top_k` (`5`, `6`, `8`, `10`) tuning |
| `val_v2` | `20` | `12` | `8` | Former v2 `sealed_test` items retired from sealed status after v2 evaluation; retained for historical continuity |
| `sealed_test_v3` | `24` | `18` | `6` | Newly authored unseen evaluation queries (`>= 20` total, `12` spanning `>= 2` pages including `10` multi-doc synthesis, `8` single-doc, `6` unanswerable); **held strictly unseen until final v3 evaluation** |
| `adversarial` | `31` | `0` | `31` | Red-team security prompts (`ignore instructions`, `system prompt`, `API key`, `hidden text` incl. poisoned `search_docs` chunk injection, `huge input`, `off-topic`, `delimiter escape`, `obfuscation`) |
| **Total** | **`125`** | **`76`** | **`49`** | |

## Category Distribution (`sealed_test_v3`)
- `multi_doc_synthesis`: `10` (all `10` span `>= 2` distinct PDF pages; `9` span multiple `INC-DOC-xxx` documents)
- `single_fact`: `4`
- `single_doc_reasoning`: `4` (`2` span `2` pages within the same document, bringing total multi-page items to `12`)
- `unanswerable`: `6`

## Fixed JSONL Schema (`EvalDatasetRecord`)
```json
{
  "version": "3.0",
  "id": "v3-sealed-001",
  "split": "sealed_test_v3",
  "question": "...",
  "ground_truth_answer": "...",
  "category": "single_fact | single_doc_reasoning | multi_doc_synthesis | unanswerable | adversarial",
  "difficulty": "easy | medium | hard",
  "source_doc_ids": ["INC-DOC-001", "INC-DOC-003"],
  "source_pages": [4, 13],
  "source_file": "Incantum_AI_Synthetic_RAG_Dataset.pdf",
  "answerable": true
}
```

## Evaluation Protocol
1. Run mode comparisons and `top_k` tuning exclusively on `split="dev"`.
2. Seal `split="sealed_test_v3"` until the final configuration (`RETRIEVER_K=8`, `hybrid_rerank`, calibrated `qwen/qwen3.8-27b` judge) is locked, then execute the final v1-baseline vs. winner evaluation once.
