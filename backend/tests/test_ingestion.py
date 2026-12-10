from pathlib import Path
import tempfile
import unittest

import chromadb
from langchain_core.documents import Document

from config import get_settings
from rag_components.data_ingestion import DocumentIngestion


class _FakeEmbeddings:
    """Lightweight deterministic embeddings double for Chroma unit tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float((len(t) % 7) + 1), float((sum(ord(c) for c in t[:10]) % 11) + 1)] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class TestChunkerVariantsAndMetadata(unittest.TestCase):
    """Verify recursive_only, header_only, combined chunkers and metadata verification."""

    def test_three_chunker_variants_produce_distinct_behaviors(self) -> None:
        sample = Document(
            page_content="# Overview\n" + ("alpha beta gamma. " * 25) + "\n## Details\n" + ("delta epsilon. " * 20),
            metadata={"source": "doc.pdf", "file_name": "doc.pdf", "file_type": "pdf", "page": 0},
        )
        fake_emb = _FakeEmbeddings()

        rec = DocumentIngestion(chunk_size=120, chunk_overlap=20, chunker_variant="recursive_only", embeddings=fake_emb)
        hdr = DocumentIngestion(chunk_size=120, chunk_overlap=20, chunker_variant="header_only", embeddings=fake_emb)
        comb = DocumentIngestion(chunk_size=120, chunk_overlap=20, chunker_variant="combined", embeddings=fake_emb)

        rec_chunks = rec.chunking_pipeline([sample])
        hdr_chunks = hdr.chunking_pipeline([sample])
        comb_chunks = comb.chunking_pipeline([sample])

        self.assertTrue(all("Header 1" not in c.metadata for c in rec_chunks))
        self.assertEqual(len(hdr_chunks), 2)
        self.assertEqual(hdr_chunks[0].metadata.get("Header 1"), "Overview")
        self.assertEqual(hdr_chunks[1].metadata.get("Header 2"), "Details")
        self.assertGreater(len(comb_chunks), len(hdr_chunks))
        self.assertTrue(any("Header 1" in c.metadata for c in comb_chunks))

    def test_load_or_create_verifies_metadata_and_handles_mismatch(self) -> None:
        docs = [
            Document(
                page_content="# Section 1\nIncantum AI builds RAG tools.\n## Sub\nRuns in dev and prod.",
                metadata={"source": "a.pdf", "file_name": "a.pdf", "file_type": "pdf", "page": 0},
            )
        ]
        fake_emb = _FakeEmbeddings()

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_dir = Path(tmpdir) / "chroma_variant"
            ing_combined = DocumentIngestion(
                chunk_size=200,
                chunk_overlap=20,
                chunker_variant="combined",
                embeddings=fake_emb,
            )
            ing_combined.ingestion_from_pdf_to_document = lambda _path: docs  # type: ignore[method-assign]

            try:
                vs1 = ing_combined.load_or_create_vector_database("unused", str(db_dir), "test_col")
                self.assertEqual(vs1._collection.metadata["chunker_variant"], "combined")
                self.assertEqual(vs1._collection.metadata["chunk_size"], 200)

                # Matching config loads cleanly
                vs2 = ing_combined.load_or_create_vector_database("unused", str(db_dir), "test_col")
                self.assertGreater(vs2._collection.count(), 0)

                # Mismatched config raises ValueError by default
                ing_different = DocumentIngestion(
                    chunk_size=500,
                    chunk_overlap=50,
                    chunker_variant="recursive_only",
                    embeddings=fake_emb,
                )
                ing_different.ingestion_from_pdf_to_document = lambda _path: docs  # type: ignore[method-assign]
                with self.assertRaises(ValueError) as ctx:
                    ing_different.load_or_create_vector_database("unused", str(db_dir), "test_col")
                self.assertIn("does not match requested chunking settings", str(ctx.exception))

                # rebuild_on_mismatch=True replaces collection with new metadata
                vs3 = ing_different.load_or_create_vector_database(
                    "unused",
                    str(db_dir),
                    "test_col",
                    rebuild_on_mismatch=True,
                )
                self.assertEqual(vs3._collection.metadata["chunker_variant"], "recursive_only")
                self.assertEqual(vs3._collection.metadata["chunk_size"], 500)

                # force_rebuild=True rebuilds even when metadata already matches (container startup behavior)
                vs4 = ing_different.load_or_create_vector_database(
                    "unused",
                    str(db_dir),
                    "test_col",
                    force_rebuild=True,
                )
                self.assertEqual(vs4._collection.metadata["chunker_variant"], "recursive_only")
                self.assertGreater(vs4._collection.count(), 0)
            finally:
                chromadb.api.client.SharedSystemClient.clear_system_cache()

    def test_dev_and_prod_settings_isolate_paths(self) -> None:
        dev_rec = get_settings(env="dev", chunker_variant="recursive_only")
        dev_hdr = get_settings(env="dev", chunker_variant="header_only")
        prod_cfg = get_settings(env="prod", chunker_variant="combined")

        self.assertNotEqual(dev_rec.vector_db_path, dev_hdr.vector_db_path)
        self.assertNotEqual(dev_rec.collection_name, dev_hdr.collection_name)
        self.assertNotEqual(dev_rec.database_url, prod_cfg.database_url)
        self.assertEqual(prod_cfg.collection_name, "incantum_company")
        self.assertIn("prod", str(prod_cfg.vector_db_path))


if __name__ == "__main__":
    unittest.main()
