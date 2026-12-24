import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from evaluation.evaluate_rag import (
    REFUSAL_PATTERNS as EVAL_REFUSAL_PATTERNS,
    _load_dataset_items,
    check_thresholds_and_write_summary,
    compute_retrieval_metrics,
    cosine_similarity,
    detect_refusal,
    evaluate_calculate_decision,
    parse_judge_json,
    run_evaluation,
    run_rag_vs_agentic_comparison,
    run_tool_experiment,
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

    def test_rag_vs_agentic_multihop_dataset_schema_and_expected_pages_fallback(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        dataset_path = repo_root / "evaluation" / "rag_vs_agentic_multihop.json"
        self.assertTrue(dataset_path.is_file(), f"Missing dataset: {dataset_path}")

        raw_payload = json.loads(dataset_path.read_text(encoding="utf-8"))
        self.assertEqual(raw_payload["metadata"]["total_questions"], 15)
        self.assertEqual(raw_payload["metadata"]["min_expected_pages"], 2)

        items = _load_dataset_items(dataset_path, "test")
        self.assertEqual(len(items), 15)

        v3_path = repo_root / "evaluation" / "rag_eval_v3.jsonl"
        existing_questions = {
            json.loads(line)["question"].strip().lower()
            for line in v3_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

        seen_ids: set[str] = set()
        for item in items:
            self.assertNotIn(item["id"], seen_ids)
            seen_ids.add(item["id"])
            self.assertTrue(item["question"].strip())
            self.assertTrue(item["ground_truth_answer"].strip())
            self.assertIs(item["answerable"], True)
            self.assertNotIn(item["question"].strip().lower(), existing_questions)

            keys = list(item.keys())
            self.assertEqual(keys.index("expected_pages"), keys.index("question") + 1)

            expected_pages = item["expected_pages"]
            self.assertGreaterEqual(len(expected_pages), 2)
            self.assertEqual(len(set(expected_pages)), len(expected_pages))
            for page in expected_pages:
                self.assertIsInstance(page, int)
                self.assertFalse(isinstance(page, bool))
                self.assertGreaterEqual(page, 1)
                self.assertLessEqual(page, 30)
            self.assertEqual(expected_pages, item["source_pages"])

        docs = [
            SimpleNamespace(page_content=f"chunk-{p}", metadata={"file_name": "doc.pdf", "page": p - 1})
            for p in [4, 18, 1, 2, 3]
        ]
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = docs
        mock_vectorstore = MagicMock()
        mock_vectorstore._collection = SimpleNamespace(metadata={"chunker_variant": "combined"})
        mock_vectorstore.as_retriever.return_value = mock_retriever

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_json = Path(tmpdir) / "expected_only.json"
            temp_json.write_text(
                json.dumps(
                    {
                        "test": [
                            {
                                "id": "fallback-001",
                                "split": "test",
                                "question": "Multi-hop fallback test?",
                                "expected_pages": [4, 18],
                                "ground_truth_answer": "Verified.",
                                "category": "multi_doc_synthesis",
                                "difficulty": "medium",
                                "answerable": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            report = run_evaluation(
                dataset_path=temp_json,
                split="test",
                ks=[5],
                mode="retrieval",
                env="dev",
                vector_db_path=Path(tmpdir) / "db",
                collection_name="col",
                vectorstore=mock_vectorstore,
                embeddings=MagicMock(),
            )

        self.assertEqual(report.results[0].expected_pages, [4, 18])
        self.assertEqual(report.results[0].page_recall, 1.0)

    def test_run_rag_vs_agentic_comparison_computes_winner_and_deltas(self) -> None:
        from langchain_core.messages import ToolMessage
        from model.sources_models import SourceChunk
        from tool.guardrails import GuardedAgentResult

        docs = [
            SimpleNamespace(page_content="Page 4 facts.", metadata={"file_name": "doc.pdf", "page": 3}),
            SimpleNamespace(page_content="Other text.", metadata={"file_name": "doc.pdf", "page": 0}),
        ]
        mock_reranker = MagicMock()
        mock_reranker.retrieve_with_timings.return_value = (
            docs,
            {"embed_ms": 2.0, "retrieve_ms": 3.0, "rerank_ms": 4.0},
        )
        mock_vs = MagicMock()
        mock_embeddings = MagicMock()
        mock_embeddings.embed_query.return_value = [1.0, 0.0]

        mock_answer_llm = MagicMock()
        mock_answer_llm.invoke.return_value = SimpleNamespace(
            content="Partial naive answer from page 4.",
            usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        )
        mock_judge_llm = MagicMock()
        mock_judge_llm.invoke.side_effect = [
            SimpleNamespace(
                content='{"correctness": 3, "groundedness": 5, "relevance": 4, "refused_appropriately": null, "reason": "Missed page 18"}'
            ),
            SimpleNamespace(
                content='{"correctness": 5, "groundedness": 5, "relevance": 5, "refused_appropriately": null, "reason": "Complete multi-hop answer"}'
            ),
        ]

        agent_result = GuardedAgentResult(
            answer="Complete answer combining page 4 and page 18.",
            tokens_used=250,
            input_tokens=200,
            output_tokens=50,
            model_calls=2,
            tool_calls=2,
            token_budget_exceeded=False,
            messages=[ToolMessage(content="[Chunk 1 (page=18)]\nBeacon Desk details.", tool_call_id="t1")],
            tools_used=["search_docs", "get_document"],
            sources=[
                SourceChunk(rank=1, file_name="doc.pdf", page=4, snippet="Page 4 facts."),
                SourceChunk(rank=2, file_name="doc.pdf", page=18, snippet="Beacon Desk details."),
            ],
            timed_out=False,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ds_path = Path(tmpdir) / "cmp.json"
            ds_path.write_text(
                json.dumps(
                    {
                        "test": [
                            {
                                "id": "mhop-test-1",
                                "split": "test",
                                "question": "Multi-hop?",
                                "expected_pages": [4, 18],
                                "source_pages": [4, 18],
                                "ground_truth_answer": "Both page 4 and page 18.",
                                "category": "multi_doc_synthesis",
                                "difficulty": "medium",
                                "answerable": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with patch("evaluation.evaluate_rag.run_guarded_agent", return_value=agent_result):
                payload = run_rag_vs_agentic_comparison(
                    dataset_path=ds_path,
                    split="test",
                    k=8,
                    delay_seconds=0.0,
                    env="dev",
                    variant="combined",
                    vectorstore=mock_vs,
                    embeddings=mock_embeddings,
                    reranker=mock_reranker,
                    answer_llm=mock_answer_llm,
                    judge_llm=mock_judge_llm,
                )

        self.assertEqual(payload["more_accurate"], "agentic_rag")
        self.assertEqual(payload["comparison_delta"]["agentic_wins"], 1)
        self.assertEqual(payload["comparison_delta"]["naive_wins"], 0)
        self.assertEqual(payload["naive_rag"]["mean_correctness"], 3.0)
        self.assertEqual(payload["agentic_rag"]["mean_correctness"], 5.0)
        self.assertEqual(payload["agentic_rag"]["mean_page_recall"], 1.0)

    def test_tool_experiment_and_calculate_keep_drop_decision_rules(self) -> None:
        from langchain_core.messages import ToolMessage
        from model.sources_models import SourceChunk
        from tool.guardrails import GuardedAgentResult

        drop_usage = evaluate_calculate_decision(
            {"total_questions": 15, "mean_correctness": 4.4, "total_tokens": 10000},
            {"total_questions": 15, "mean_correctness": 4.6, "total_tokens": 10500, "questions_using_calculate": 2, "total_calculate_calls": 2},
        )
        self.assertEqual(drop_usage["decision"], "drop")
        self.assertTrue(any("usage_lt_3" in rule for rule in drop_usage["triggered_rules"]))

        drop_gain = evaluate_calculate_decision(
            {"total_questions": 15, "mean_correctness": 4.4, "total_tokens": 10000},
            {"total_questions": 15, "mean_correctness": 4.4, "total_tokens": 10200, "questions_using_calculate": 5, "total_calculate_calls": 5},
        )
        self.assertEqual(drop_gain["decision"], "drop")
        self.assertTrue(any("no_correctness_gain" in rule for rule in drop_gain["triggered_rules"]))

        drop_tokens = evaluate_calculate_decision(
            {"total_questions": 15, "mean_correctness": 4.4, "total_tokens": 10000},
            {"total_questions": 15, "mean_correctness": 4.8, "total_tokens": 11500, "questions_using_calculate": 5, "total_calculate_calls": 5},
        )
        self.assertEqual(drop_tokens["decision"], "drop")
        self.assertTrue(any("token_overhead_gt_10pct" in rule for rule in drop_tokens["triggered_rules"]))

        keep_all = evaluate_calculate_decision(
            {"total_questions": 15, "mean_correctness": 4.0, "total_tokens": 10000},
            {"total_questions": 15, "mean_correctness": 4.5, "total_tokens": 10800, "questions_using_calculate": 4, "total_calculate_calls": 4},
        )
        self.assertEqual(keep_all["decision"], "keep")
        self.assertEqual(keep_all["triggered_rules"], [])

        two_res = GuardedAgentResult(
            answer="Two-tool answer.",
            tokens_used=200,
            input_tokens=160,
            output_tokens=40,
            model_calls=2,
            tool_calls=1,
            token_budget_exceeded=False,
            messages=[ToolMessage(content="[Chunk 1 (page=4)]\nFacts.", name="search_docs", tool_call_id="t1")],
            tools_used=["search_docs"],
            sources=[SourceChunk(rank=1, file_name="doc.pdf", page=4, snippet="Facts.")],
            timed_out=False,
        )
        three_res = GuardedAgentResult(
            answer="Three-tool answer.",
            tokens_used=250,
            input_tokens=200,
            output_tokens=50,
            model_calls=3,
            tool_calls=2,
            token_budget_exceeded=False,
            messages=[
                ToolMessage(content="[Chunk 1 (page=4)]\nFacts.", name="search_docs", tool_call_id="t1"),
                ToolMessage(content="14", name="calculate", tool_call_id="t2"),
            ],
            tools_used=["search_docs", "calculate"],
            sources=[SourceChunk(rank=1, file_name="doc.pdf", page=4, snippet="Facts.")],
            timed_out=False,
        )
        mock_judge = MagicMock()
        mock_judge.invoke.side_effect = [
            SimpleNamespace(content='{"correctness": 4, "groundedness": 5, "relevance": 5, "refused_appropriately": null, "reason": "Good"}'),
            SimpleNamespace(content='{"correctness": 5, "groundedness": 5, "relevance": 5, "refused_appropriately": null, "reason": "Better"}'),
        ]
        mock_embeddings = MagicMock()
        mock_embeddings.embed_query.return_value = [1.0, 0.0]

        with tempfile.TemporaryDirectory() as tmpdir:
            ds_path = Path(tmpdir) / "tool_exp.json"
            ds_path.write_text(
                json.dumps(
                    {
                        "test": [
                            {
                                "id": "mhop-t1",
                                "split": "test",
                                "question": "Multi-hop math?",
                                "expected_pages": [4, 22],
                                "source_pages": [4, 22],
                                "ground_truth_answer": "14.",
                                "category": "multi_doc_synthesis",
                                "difficulty": "medium",
                                "answerable": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with patch("evaluation.evaluate_rag.run_guarded_agent", side_effect=[two_res, three_res]):
                payload = run_tool_experiment(
                    dataset_path=ds_path,
                    split="test",
                    delay_seconds=0.0,
                    env="dev",
                    variant="combined",
                    vectorstore=MagicMock(),
                    embeddings=mock_embeddings,
                    reranker=MagicMock(),
                    answer_llm=MagicMock(),
                    judge_llm=mock_judge,
                )

        self.assertEqual(payload["decision"], "drop")
        self.assertEqual(payload["questions_using_calculate"], 1)
        self.assertEqual(payload["total_calculate_calls"], 1)
        self.assertEqual(payload["token_delta_pct"], 25.0)
        self.assertEqual(payload["get_document_page_bounds"], "1 <= page <= 30 (retained)")


if __name__ == "__main__":
    unittest.main()
