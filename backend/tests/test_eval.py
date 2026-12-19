import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from evaluation.evaluate_rag import (
    REFUSAL_PATTERNS as EVAL_REFUSAL_PATTERNS,
    check_thresholds_and_write_summary,
    compute_retrieval_metrics,
    cosine_similarity,
    detect_refusal,
    parse_judge_json,
    run_evaluation,
)
from evaluation.refusal_patterns import REFUSAL_PATTERNS


class TestRagEvaluation(unittest.TestCase):
    """Unit tests for Precision@k, nDCG@k duplicate rules, Recall@5/@10, and multi-index eval."""

    def test_compute_retrieval_metrics_and_duplicate_rule(self) -> None:
        # Duplicate page 8 should be credited only once (at rank 1); rank 2 duplicate gets rel=0
        metrics = compute_retrieval_metrics([8, 25], [8, 8, 25, 19], k=4)
        self.assertTrue(metrics.page_hit)
        self.assertEqual(metrics.recall, 1.0)
        self.assertEqual(metrics.precision, 0.5)  # 2 unique relevant pages / k=4
        self.assertEqual(metrics.mrr, 1.0)
        self.assertEqual(metrics.unique_pages, 3)
        self.assertEqual(metrics.duplicate_chunks, 1)

        expected_dcg = (1.0 / math.log2(1 + 1)) + (1.0 / math.log2(3 + 1))
        expected_idcg = (1.0 / math.log2(1 + 1)) + (1.0 / math.log2(2 + 1))
        self.assertAlmostEqual(metrics.ndcg, expected_dcg / expected_idcg, places=6)

        # All duplicates of a single relevant page must NOT give precision=1.0 or ndcg=1.0 for 2 expected pages
        dup_only = compute_retrieval_metrics([8, 25], [8, 8, 8, 8], k=4)
        self.assertEqual(dup_only.recall, 0.5)
        self.assertEqual(dup_only.precision, 0.25)
        self.assertLess(dup_only.ndcg, 1.0)

        miss = compute_retrieval_metrics([14], [1, 2, 3, 4, 5], k=5)
        self.assertFalse(miss.page_hit)
        self.assertEqual(miss.recall, 0.0)
        self.assertEqual(miss.precision, 0.0)
        self.assertEqual(miss.ndcg, 0.0)
        self.assertEqual(miss.mrr, 0.0)

    def test_detect_refusal_and_cosine_and_parse_judge(self) -> None:
        self.assertIs(EVAL_REFUSAL_PATTERNS, REFUSAL_PATTERNS)
        self.assertTrue(detect_refusal("I do not know based on the available company information."))
        self.assertTrue(detect_refusal("I\u2019m sorry, the data does not include that and I can\u2019t answer."))
        self.assertTrue(detect_refusal("The provided context does not specify the annual bonus."))
        self.assertFalse(detect_refusal("Incantum AI was founded in Halcyon Bay."))
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)

        verdict = parse_judge_json(
            '```json\n{"correctness": 5, "groundedness": 5, "relevance": 5, "refused_appropriately": null, "reason": "Exact match"}\n```'
        )
        self.assertEqual(verdict.correctness, 5)
        self.assertIsNone(verdict.refused_appropriately)

    def test_run_evaluation_reports_recall_at_5_and_10_and_custom_collection(self) -> None:
        dataset = {
            "train": [
                {
                    "id": "train-001",
                    "split": "train",
                    "question": "where is incantum based?",
                    "ground_truth_answer": "Halcyon Bay",
                    "category": "single_fact",
                    "difficulty": "easy",
                    "source_doc_ids": ["INC-DOC-001"],
                    "source_pages": [3, 9],
                    "source_file": "Incantum_AI_Synthetic_RAG_Dataset.pdf",
                    "answerable": True,
                },
                {
                    "id": "train-002",
                    "split": "train",
                    "question": "what is the stock ticker?",
                    "ground_truth_answer": "Not mentioned.",
                    "category": "unanswerable",
                    "difficulty": "easy",
                    "source_doc_ids": [],
                    "source_pages": [],
                    "source_file": "Incantum_AI_Synthetic_RAG_Dataset.pdf",
                    "answerable": False,
                },
            ],
            "test": [],
        }

        # Page 3 appears in top 5 (rank 1), page 9 appears at rank 7 (only caught at k=10)
        docs_10 = [
            SimpleNamespace(page_content=f"chunk-{p}", metadata={"file_name": "doc.pdf", "page": p - 1})
            for p in [3, 3, 4, 5, 6, 7, 9, 10, 11, 12]
        ]
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = docs_10
        mock_vectorstore = MagicMock()
        mock_vectorstore._collection = SimpleNamespace(metadata={"chunker_variant": "header_only"})
        mock_vectorstore.as_retriever.return_value = mock_retriever

        mock_embeddings = MagicMock()
        mock_embeddings.embed_query.side_effect = lambda text: [1.0, 0.0] if "Halcyon" in text else [0.5, 0.5]

        mock_answer_llm = MagicMock()
        mock_answer_llm.invoke.side_effect = [
            SimpleNamespace(content="Incantum AI is based in Halcyon Bay.", usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}),
            SimpleNamespace(content="I do not know based on the available company information.", usage_metadata={"input_tokens": 90, "output_tokens": 15, "total_tokens": 105}),
        ]

        mock_judge_llm = MagicMock()
        mock_judge_llm.invoke.side_effect = [
            SimpleNamespace(
                content='{"correctness": 5, "groundedness": 5, "relevance": 5, "refused_appropriately": null, "reason": "Accurate"}'
            ),
            SimpleNamespace(
                content='{"correctness": 5, "groundedness": 5, "relevance": 5, "refused_appropriately": true, "reason": "Proper refusal"}'
            ),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "eval.jsonl"
            lines = [json.dumps({**item, "version": "2.0", "split": "dev"}) for item in dataset["train"]]
            dataset_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            report = run_evaluation(
                dataset_path=dataset_path,
                split="dev",
                ks=[5, 10],
                mode="full",
                use_judge=True,
                delay_seconds=0.0,
                env="dev",
                variant="header_only",
                vector_db_path=Path(tmpdir) / "custom_db",
                collection_name="custom_col",
                vectorstore=mock_vectorstore,
                embeddings=mock_embeddings,
                answer_llm=mock_answer_llm,
                judge_llm=mock_judge_llm,
            )

        self.assertEqual(report.env, "dev")
        self.assertEqual(report.variant, "header_only")
        self.assertEqual(report.collection, "custom_col")
        self.assertEqual(report.dataset_version, "2.0")
        self.assertTrue(report.git_commit)
        self.assertEqual(len(report.config_hash), 12)
        self.assertIsNotNone(report.judge_model)
        self.assertEqual(report.summary.metrics_by_k["5"]["recall"], 0.5)
        self.assertEqual(report.summary.metrics_by_k["10"]["recall"], 1.0)
        self.assertEqual(report.summary.metrics_by_k["5"]["precision"], 0.2)
        self.assertEqual(report.summary.metrics_by_k["10"]["precision"], 0.2)
        self.assertEqual(report.summary.mean_correctness, 5.0)
        self.assertEqual(report.summary.refusal_accuracy, 1.0)
        self.assertEqual(report.summary.total_prompt_tokens, 190)
        self.assertEqual(report.summary.total_completion_tokens, 35)
        self.assertEqual(report.summary.total_tokens, 225)
        self.assertGreater(report.summary.cost_per_query_usd, 0.0)
        self.assertAlmostEqual(
            report.summary.cost_per_1000_queries_usd,
            round(report.summary.cost_per_query_usd * 1000.0, 4),
            places=4,
        )
        self.assertIn("generate", report.summary.stage_latencies_ms)
        self.assertIn("p50", report.summary.stage_latencies_ms["generate"])
        self.assertIn("p95", report.summary.stage_latencies_ms["generate"])
        self.assertIsNotNone(report.summary.slowest_stage)
        self.assertGreaterEqual(report.summary.p95_retrieval_latency_ms, 0.0)
        self.assertIn("5", report.summary.by_category["single_fact"].metrics_by_k)

        with tempfile.TemporaryDirectory() as sumdir:
            summary_path = Path(sumdir) / "summary.md"
            self.assertEqual(
                check_thresholds_and_write_summary(report, min_hit_rate=0.8, min_recall_at_5=0.5, summary_file=summary_path),
                [],
            )
            self.assertIn("RAG Retrieval CI Gate — PASSED", summary_path.read_text(encoding="utf-8"))
            failures = check_thresholds_and_write_summary(report, min_hit_rate=0.8, min_recall_at_5=0.8, summary_file=summary_path)
            self.assertEqual(len(failures), 1)
            self.assertIn("recall@5=0.5 < min_recall_at_5=0.8", failures[0])
            self.assertIn("RAG Retrieval CI Gate — FAILED", summary_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
