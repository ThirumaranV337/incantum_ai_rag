# Incantum AI RAG Evaluation Dataset (`v2.0`)

- **File:** `evaluation/rag_eval_v2.jsonl`
- **Version:** `2.0`
- **Format:** JSON Lines (`.jsonl`), one schema-validated `EvalDatasetRecord` per line
- **Source Corpus:** `backend/knowledge/Incantum_AI_Synthetic_RAG_Dataset.pdf` (30 pages, synthetic documents `INC-DOC-001` through `INC-DOC-008`)

## Split Summary

| Split | Total | Answerable | Unanswerable | Purpose |
| --- | ---: | ---: | ---: | --- |
| `dev` | `50` | `46` | `4` | Migrated from v1 (`rag_eval_dataset.json`); used to compare retrieval modes (`dense`, `hybrid`, `dense_rerank`, `hybrid_rerank`) and tune hyperparameters |
| `sealed_test` | `20` | `12` | `8` | Newly authored unseen queries + expanded unanswerable guardrail checks; **never used for tuning** and executed once at the end |
| **Total** | **`70`** | **`58`** | **`12`** | |

## Category Distribution (`sealed_test`)
- `single_fact`: `7`
- `single_doc_reasoning`: `2`
- `multi_doc_synthesis`: `3`
- `unanswerable`: `8`

## Fixed JSONL Schema (`EvalDatasetRecord`)
```json
{
  "version": "2.0",
  "id": "sealed-001",
  "split": "sealed_test",
  "question": "...",
  "ground_truth_answer": "...",
  "category": "single_fact | single_doc_reasoning | multi_doc_synthesis | unanswerable",
  "difficulty": "easy | medium | hard",
  "source_doc_ids": ["INC-DOC-001"],
  "source_pages": [3, 4],
  "source_file": "Incantum_AI_Synthetic_RAG_Dataset.pdf",
  "answerable": true
}
```

## Evaluation Protocol
1. Run tuning and 4-mode comparisons exclusively on `split="dev"`.
2. Seal `split="sealed_test"` until the winning configuration is locked, then run final v1-baseline vs. best-winner evaluation once.
