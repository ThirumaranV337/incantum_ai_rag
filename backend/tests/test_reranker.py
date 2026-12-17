from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from langchain_core.documents import Document

from rag_components.hybrid_reranker import HybridReranker


class _FakeCrossEncoder:
    """Deterministic cross-encoder double scoring documents by keyword match."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for _query, passage in pairs:
            if "exact_winner" in passage:
                scores.append(0.99)
            elif "partial_match" in passage:
                scores.append(0.65)
            else:
                scores.append(0.10)
        return scores


class TestHybridReranker(unittest.TestCase):
    """Unit tests for Hybrid (Dense + BM25 RRF) retrieval and Cross-Encoder reranking."""

    def test_hybrid_rrf_fuses_dense_and_bm25_and_cross_encoder_reranks(self) -> None:
        doc_dense_only = Document(page_content="semantic overview of cloud regions", metadata={"page": 3, "start_index": 0})
        doc_bm25_winner = Document(
            page_content="exact_winner incctl rollback command manual recovery",
            metadata={"page": 24, "start_index": 0},
        )
        doc_both = Document(
            page_content="partial_match deployment policy and rollback notes",
            metadata={"page": 24, "start_index": 500},
        )

        mock_vectorstore = MagicMock()
        mock_vectorstore._collection = SimpleNamespace(
            get=MagicMock(
                return_value={
                    "documents": [doc_dense_only.page_content, doc_bm25_winner.page_content, doc_both.page_content],
                    "metadatas": [doc_dense_only.metadata, doc_bm25_winner.metadata, doc_both.metadata],
                }
            )
        )
        # Dense search misses doc_bm25_winner in rank 1, putting doc_dense_only first
        mock_vectorstore.similarity_search.return_value = [doc_dense_only, doc_both]

        reranker = HybridReranker(
            vectorstore=mock_vectorstore,
            reranker_model=None,
            cross_encoder=_FakeCrossEncoder(),
        )

        candidates = reranker.retrieve_hybrid("incctl rollback", candidate_k=3)
        self.assertEqual(len(candidates), 3)
        self.assertTrue(any("incctl rollback" in d.page_content for d in candidates))

        top_docs = reranker.retrieve_and_rerank("incctl rollback", candidate_k=3, top_k=2)
        self.assertEqual(len(top_docs), 2)
        self.assertIn("exact_winner", top_docs[0].page_content)
        self.assertIn("partial_match", top_docs[1].page_content)

    def test_dense_rerank_skips_bm25_and_reranks_dense_candidates(self) -> None:
        doc_low = Document(page_content="low relevance passage", metadata={"page": 1, "start_index": 0})
        doc_high = Document(page_content="exact_winner dense passage", metadata={"page": 2, "start_index": 0})
        mock_vectorstore = MagicMock()
        mock_vectorstore._collection = SimpleNamespace(get=MagicMock(return_value={"documents": [], "metadatas": []}))
        mock_vectorstore.similarity_search.return_value = [doc_low, doc_high]

        reranker = HybridReranker(vectorstore=mock_vectorstore, reranker_model=None, cross_encoder=_FakeCrossEncoder())
        top_docs = reranker.retrieve_dense_and_rerank("query", candidate_k=10, top_k=1)
        mock_vectorstore.similarity_search.assert_called_once_with("query", k=10)
        self.assertEqual(len(top_docs), 1)
        self.assertIn("exact_winner", top_docs[0].page_content)

        mock_vectorstore.similarity_search_by_vector.return_value = [doc_low, doc_high]
        mock_vectorstore._embedding_function = SimpleNamespace(embed_query=lambda _q: [0.1, 0.2])
        timed_docs, timings = reranker.retrieve_with_timings(
            "query", retrieval_mode="dense_rerank", candidate_k=10, top_k=1
        )
        self.assertEqual(len(timed_docs), 1)
        self.assertIn("embed_ms", timings)
        self.assertIn("retrieve_ms", timings)
        self.assertIn("rerank_ms", timings)


if __name__ == "__main__":
    unittest.main()
