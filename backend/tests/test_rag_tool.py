import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.tools import BaseTool
from pydantic import ValidationError

from config import get_settings
import tool.rag_tool as rag_tool
from tool.rag_tool import (
    calculate,
    configure_search_backend,
    get_document,
    get_rag_tools,
    reset_search_backend,
    search_docs,
)


class TestRagTool(unittest.TestCase):
    """Unit tests for LangChain tools in backend/tool/rag_tool.py."""

    def setUp(self) -> None:
        reset_search_backend()

    def tearDown(self) -> None:
        reset_search_backend()

    def test_search_docs_langchain_tool_metadata_and_docstring_schema(self) -> None:
        self.assertIsInstance(search_docs, BaseTool)
        self.assertEqual(search_docs.name, "search_docs")
        self.assertIn("page numbers", search_docs.description)
        schema = search_docs.get_input_schema().model_json_schema()
        self.assertIn("query", schema["properties"])
        self.assertIn("Incantum AI", schema["properties"]["query"]["description"])

    def test_search_docs_lazy_initializes_once_and_formats_page_numbers(self) -> None:
        mock_vs = MagicMock()
        mock_ingestion = MagicMock()
        mock_ingestion.load_or_create_vector_database.return_value = mock_vs

        mock_reranker = MagicMock()
        mock_reranker.retrieve_with_timings.return_value = (
            [
                SimpleNamespace(
                    page_content="Incantum AI HQ is at 400 Lantern Quay, Halcyon Bay.",
                    metadata={
                        "file_name": "Incantum_AI_Synthetic_RAG_Dataset.pdf",
                        "page": 2,
                        "Header 1": "Company Overview",
                        "Header 2": "Headquarters",
                        "source": "C:\\secret\\host\\path\\Incantum_AI_Synthetic_RAG_Dataset.pdf",
                    },
                )
            ],
            {"embed_ms": 5.0, "retrieve_ms": 2.0, "rerank_ms": 10.0},
        )
        fake_settings = get_settings(env="dev", chunker_variant="combined")

        with (
            patch.object(rag_tool, "get_settings", return_value=fake_settings),
            patch.object(rag_tool, "DocumentIngestion", return_value=mock_ingestion) as ingestion_cls,
            patch.object(rag_tool, "HybridReranker", return_value=mock_reranker) as reranker_cls,
        ):
            out1 = search_docs.invoke({"query": "Where is Incantum AI headquartered?"})
            out2 = search_docs.invoke({"query": "Headquarters location"})

        ingestion_cls.assert_called_once()
        reranker_cls.assert_called_once()
        mock_ingestion.load_or_create_vector_database.assert_called_once()
        self.assertEqual(mock_reranker.retrieve_with_timings.call_count, 2)
        self.assertIn("[Chunk 1 (file=Incantum_AI_Synthetic_RAG_Dataset.pdf, page=3, section=Company Overview > Headquarters)]", out1)
        self.assertIn("400 Lantern Quay, Halcyon Bay", out1)
        self.assertNotIn("C:\\secret", out1)
        self.assertEqual(out1, out2)

    def test_search_docs_dense_mode_and_edge_cases(self) -> None:
        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = [
            SimpleNamespace(
                page_content="Dense chunk content.",
                metadata={"file_name": "doc.pdf", "page": 0},
            )
        ]
        settings = get_settings(env="dev", chunker_variant="combined")
        settings.retrieval_mode = "dense"
        settings.retriever_k = 3
        configure_search_backend(vectorstore=mock_vs, reranker=None, settings=settings)

        self.assertEqual(search_docs.invoke({"query": "   "}), "Query must not be empty.")

        res = search_docs.invoke({"query": "Test dense"})
        mock_vs.similarity_search.assert_called_once_with("Test dense", k=3)
        self.assertIn("[Chunk 1 (file=doc.pdf, page=1)]", res)
        self.assertIn("Dense chunk content.", res)

        mock_vs.similarity_search.return_value = []
        self.assertEqual(search_docs.invoke({"query": "Nothing"}), "No matching document chunks found.")

    def test_get_document_langchain_tool_metadata_and_docstring_schema(self) -> None:
        self.assertIsInstance(get_document, BaseTool)
        self.assertEqual(get_document.name, "get_document")
        self.assertIn("1-based page number", get_document.description)
        schema = get_document.get_input_schema().model_json_schema()
        self.assertIn("page", schema["properties"])
        self.assertEqual(schema["properties"]["page"]["type"], "integer")
        self.assertEqual(schema["properties"]["page"]["minimum"], 1)
        self.assertEqual(schema["properties"]["page"]["maximum"], 30)
        self.assertIn("1-based page number", schema["properties"]["page"]["description"])

    def test_get_document_returns_sorted_page_chunks_and_shares_singleton(self) -> None:
        mock_vs = MagicMock()
        mock_vs._collection.get.return_value = {
            "documents": ["Second chunk on page 3.", "First chunk on page 3."],
            "metadatas": [
                {
                    "file_name": "Incantum_AI_Synthetic_RAG_Dataset.pdf",
                    "page": 2,
                    "start_index": 500,
                    "Header 1": "Overview",
                    "source": "C:\\secret\\host\\path\\Incantum_AI_Synthetic_RAG_Dataset.pdf",
                },
                {
                    "file_name": "Incantum_AI_Synthetic_RAG_Dataset.pdf",
                    "page": 2,
                    "start_index": 0,
                    "Header 1": "Overview",
                    "source": "C:\\secret\\host\\path\\Incantum_AI_Synthetic_RAG_Dataset.pdf",
                },
            ],
        }
        mock_ingestion = MagicMock()
        mock_ingestion.load_or_create_vector_database.return_value = mock_vs
        mock_reranker = MagicMock()
        mock_reranker.retrieve_with_timings.return_value = ([], {})
        fake_settings = get_settings(env="dev", chunker_variant="combined")

        with (
            patch.object(rag_tool, "get_settings", return_value=fake_settings),
            patch.object(rag_tool, "DocumentIngestion", return_value=mock_ingestion) as ingestion_cls,
            patch.object(rag_tool, "HybridReranker", return_value=mock_reranker) as reranker_cls,
        ):
            _ = search_docs.invoke({"query": "Headquarters"})
            page_output = get_document.invoke({"page": 3})

        ingestion_cls.assert_called_once()
        reranker_cls.assert_called_once()
        mock_vs._collection.get.assert_called_once_with(
            where={"page": 2},
            include=["documents", "metadatas"],
        )
        self.assertIn("[Chunk 1 (file=Incantum_AI_Synthetic_RAG_Dataset.pdf, page=3, section=Overview)]\nFirst chunk on page 3.", page_output)
        self.assertIn("[Chunk 2 (file=Incantum_AI_Synthetic_RAG_Dataset.pdf, page=3, section=Overview)]\nSecond chunk on page 3.", page_output)
        self.assertLess(page_output.index("First chunk"), page_output.index("Second chunk"))
        self.assertNotIn("C:\\secret", page_output)

    def test_get_document_invalid_and_missing_page_edge_cases(self) -> None:
        mock_vs = MagicMock()
        mock_vs._collection.get.return_value = {"documents": [], "metadatas": []}
        configure_search_backend(vectorstore=mock_vs, reranker=None, settings=get_settings(env="dev"))

        for bad_page in (0, -2, 31):
            with self.subTest(bad_page=bad_page):
                with self.assertRaises(ValidationError):
                    get_document.invoke({"page": bad_page})
                self.assertEqual(get_document.func(bad_page), "Page number must be between 1 and 30.")
        self.assertEqual(get_document.func(True), "Page number must be between 1 and 30.")
        mock_vs._collection.get.assert_not_called()

        self.assertEqual(get_document.invoke({"page": 29}), "No content found for page 29.")
        mock_vs._collection.get.assert_called_once_with(
            where={"page": 28},
            include=["documents", "metadatas"],
        )

    def test_calculate_safe_arithmetic_and_switch_toggle(self) -> None:
        self.assertIsInstance(calculate, BaseTool)
        self.assertEqual(calculate.name, "calculate")
        self.assertIn("arithmetic", calculate.description)
        self.assertEqual(calculate.invoke({"expression": "2 + 3 * (4 - 1)"}), "11")
        self.assertEqual(calculate.invoke({"expression": "-5 + 12.5 / 2"}), "1.25")
        self.assertEqual(calculate.invoke({"expression": "10 / (2 - 2)"}), "Division by zero is not allowed.")
        self.assertEqual(calculate.invoke({"expression": "   "}), "Expression must not be empty.")
        self.assertIn("at most 200", calculate.invoke({"expression": "1+" * 110 + "1"}))
        for bad_expr in ("__import__('os').system('x')", "2 ** 10", "10 % 3", "(1).__class__"):
            with self.subTest(bad_expr=bad_expr):
                out = calculate.invoke({"expression": bad_expr})
                self.assertTrue(out.startswith("Invalid ") or out.startswith("Unsupported "))

        self.assertEqual([t.name for t in get_rag_tools(include_calculate=False)], ["search_docs", "get_document"])
        self.assertEqual(
            [t.name for t in get_rag_tools(include_calculate=True)],
            ["search_docs", "get_document", "calculate"],
        )
        with patch.dict(os.environ, {"ENABLE_CALCULATE_TOOL": "false"}, clear=False):
            self.assertEqual([t.name for t in get_rag_tools()], ["search_docs", "get_document"])
        with patch.dict(os.environ, {"ENABLE_CALCULATE_TOOL": "true"}, clear=False):
            self.assertEqual([t.name for t in get_rag_tools()], ["search_docs", "get_document", "calculate"])


if __name__ == "__main__":
    unittest.main()
