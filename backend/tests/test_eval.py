import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from evaluation.evaluate_rag import (
    compute_retrieval_metrics,
    cosine_similarity,
    detect_refusal,
    parse_judge_json,
    run_evaluation,
)


class TestRagEvaluation(unittest.TestCase):
    """Unit tests for Stage A retrieval and Stage B generation/judge evaluation logic."""

    def test_compute_retrieval_metrics(self) -> None:
        hit, recall, mrr = compute_retrieval_metrics([8, 25], [3, 25, 10, 8])
        self.assertTrue(hit)
        self.assertEqual(recall, 1.0)
        self.assertEqual(mrr, 0.5)

        miss_hit, miss_recall, miss_mrr = compute_retrieval_metrics([14], [1, 2, 3])
        self.assertFalse(miss_hit)
        self.assertEqual(miss_recall, 0.0)
        self.assertEqual(miss_mrr, 0.0)

    def test_detect_refusal_and_cosine_and_parse_judge(self) -> None:
        self.assertTrue(detect_refusal("I do not know based on the available company information."))
        self.assertTrue(detect_refusal("I\u2019m sorry, the data does not include that and I can\u2019t answer."))
        self.assertFalse(detect_refusal("Incantum AI was founded in Halcyon Bay."))
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)

        verdict = parse_judge_json(
            '```json\n{"correctness": 5, "groundedness": 5, "relevance": 5, "refused_appropriately": null, "reason": "Exact match"}\n```'
        )
        self.assertEqual(verdict.correctness, 5)
        self.assertIsNone(verdict.refused_appropriately)

    def test_run_evaluation_full_with_mocks(self) -> None:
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
                    "source_pages": [3],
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

        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = [
            SimpleNamespace(
                page_content="Incantum AI is headquartered in Halcyon Bay.",
                metadata={"file_name": "Incantum_AI_Synthetic_RAG_Dataset.pdf", "page": 2},
            )
        ]
        mock_vectorstore = MagicMock()
        mock_vectorstore.as_retriever.return_value = mock_retriever

        mock_embeddings = MagicMock()
        mock_embeddings.embed_query.side_effect = lambda text: [1.0, 0.0] if "Halcyon" in text else [0.5, 0.5]

        mock_answer_llm = MagicMock()
        mock_answer_llm.invoke.side_effect = [
            SimpleNamespace(content="Incantum AI is based in Halcyon Bay."),
            SimpleNamespace(content="I do not know based on the available company information."),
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
            dataset_path = Path(tmpdir) / "eval.json"
            dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

            report = run_evaluation(
                dataset_path=dataset_path,
                split="train",
                k=4,
                mode="full",
                use_judge=True,
                delay_seconds=0.0,
                vectorstore=mock_vectorstore,
                embeddings=mock_embeddings,
                answer_llm=mock_answer_llm,
                judge_llm=mock_judge_llm,
            )

        self.assertEqual(report.summary.total_questions, 2)
        self.assertEqual(report.summary.page_hit_rate, 1.0)
        self.assertEqual(report.summary.mean_page_recall, 1.0)
        self.assertEqual(report.summary.mrr, 1.0)
        self.assertEqual(report.summary.mean_correctness, 5.0)
        self.assertEqual(report.summary.mean_groundedness, 5.0)
        self.assertEqual(report.summary.refusal_accuracy, 1.0)


if __name__ == "__main__":
    unittest.main()
