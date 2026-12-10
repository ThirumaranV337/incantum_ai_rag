from hashlib import sha256
from pathlib import Path
from typing import Literal

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

ChunkerVariant = Literal["recursive_only", "header_only", "combined"]
HEADERS_TO_SPLIT_ON = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
]


class DocumentIngestion:
    """
    Configurable PDF ingestion pipeline supporting three chunker variants:
      - recursive_only
      - header_only
      - combined
    """

    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-mpnet-base-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        device: str = "cpu",
        chunker_variant: ChunkerVariant = "combined",
        embeddings: HuggingFaceEmbeddings | None = None,
    ):
        if chunker_variant not in ("recursive_only", "header_only", "combined"):
            raise ValueError(f"Unsupported chunker_variant: {chunker_variant}")

        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunker_variant: ChunkerVariant = chunker_variant
        self.headers_signature = (
            "none"
            if chunker_variant == "recursive_only"
            else ";".join(marker for marker, _name in HEADERS_TO_SPLIT_ON)
        )

        # Allow injecting shared/mocked embeddings without reloading weights across variants
        self.embeddings = embeddings or HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
        )

        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=HEADERS_TO_SPLIT_ON,
            strip_headers=False,
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            add_start_index=True,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def expected_collection_metadata(self) -> dict[str, str | int]:
        """Return canonical chunking/embedding metadata persisted on the Chroma collection."""
        return {
            "chunker_variant": self.chunker_variant,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "embedding_model": self.embedding_model,
            "headers_to_split_on": self.headers_signature,
        }

    # ---------------------------------------------------------
    # 1. PDF -> LANGCHAIN DOCUMENTS
    # ---------------------------------------------------------

    def ingestion_from_pdf_to_document(self, path_name: str):

        root_path = Path(path_name)

        if not root_path.exists():
            raise FileNotFoundError(
                f"Directory does not exist: {root_path}"
            )

        if not root_path.is_dir():
            raise NotADirectoryError(
                f"Expected a directory: {root_path}"
            )

        pdf_files = sorted(
            root_path.rglob("*.pdf")
        )

        if not pdf_files:
            raise FileNotFoundError(
                f"No PDF files found in: {root_path}"
            )

        documents = []

        for pdf_path in pdf_files:

            print(f"Reading PDF: {pdf_path.name}")

            loader = PyMuPDF4LLMLoader(
                file_path=str(pdf_path),
                mode="page",
            )

            docs = loader.load()

            # Add custom metadata
            for doc in docs:

                doc.metadata.update({
                    "source": str(pdf_path.resolve()),
                    "file_name": pdf_path.name,
                    "file_type": "pdf",
                })

            documents.extend(docs)

        print(f"Total PDF documents loaded: {len(documents)}")

        return documents

    # ---------------------------------------------------------
    # 2. SINGLE PDF -> LANGCHAIN DOCUMENTS
    # ---------------------------------------------------------

    

    # ---------------------------------------------------------
    # 3. DOCUMENTS -> CHUNKS
    # ---------------------------------------------------------

    def chunking_pipeline(self, documents):

        if not documents:
            raise ValueError("No documents provided for chunking.")

        if self.chunker_variant == "recursive_only":
            chunks = self.text_splitter.split_documents(documents)
        else:
            header_chunks = []
            for document in documents:
                split_docs = self.markdown_splitter.split_text(document.page_content)
                for split_doc in split_docs:
                    split_doc.metadata.update(document.metadata)
                header_chunks.extend(split_docs)

            chunks = (
                header_chunks
                if self.chunker_variant == "header_only"
                else self.text_splitter.split_documents(header_chunks)
            )

        final_chunks = [chunk for chunk in chunks if chunk.page_content.strip()]
        print(f"Total chunks created ({self.chunker_variant}): {len(final_chunks)}")
        return final_chunks

    # ---------------------------------------------------------
    # 4. CHUNKS -> CHROMADB
    # ---------------------------------------------------------

    def pdf_to_vector_database(
        self,
        path_name: str,
        vector_name: str,
        collection_name: str = "incantum_company",
    ):

        # Load PDFs
        documents = self.ingestion_from_pdf_to_document(
            path_name
        )

        # Create chunks
        chunks = self.chunking_pipeline(
            documents
        )

        # Initialize persistent ChromaDB with chunking metadata
        vectorstore = Chroma(
            collection_name=collection_name,
            persist_directory=vector_name,
            embedding_function=self.embeddings,
            collection_metadata=self.expected_collection_metadata(),
        )

        # Generate deterministic IDs to avoid
        # inserting duplicate chunks on reruns
        chunk_ids = []

        for index, chunk in enumerate(chunks):

            unique_text = (
                f"{self.chunker_variant}:"
                f"{chunk.metadata.get('source', '')}:"
                f"{chunk.metadata.get('page', '')}:"
                f"{index}:"
                f"{chunk.page_content}"
            )

            chunk_id = sha256(
                unique_text.encode("utf-8")
            ).hexdigest()

            chunk_ids.append(chunk_id)

        # Insert or update chunks
        vectorstore.add_documents(
            documents=chunks,
            ids=chunk_ids,
        )

        print(
            "Vector database ingestion completed."
        )

        print(
            f"Total stored chunks: "
            f"{vectorstore._collection.count()}"
        )

        return vectorstore

    # ---------------------------------------------------------
    # 5. SINGLE PDF -> CHROMADB
    # ---------------------------------------------------------

    def pdf_to_vector_database_for_live_user(
        self,
        path_name: str,
        vector_name: str,
        collection_name: str = "user_documents",
    ):

        documents = (
            self.ingestion_from_pdf_to_document_for_user_live(
                path_name
            )
        )

        chunks = self.chunking_pipeline(
            documents
        )

        vectorstore = Chroma(
            collection_name=collection_name,
            persist_directory=vector_name,
            embedding_function=self.embeddings,
        )

        chunk_ids = []

        for chunk in chunks:

            unique_text = (
                f"{chunk.metadata.get('source', '')}"
                f"{chunk.metadata.get('page', '')}"
                f"{chunk.page_content}"
            )

            chunk_ids.append(
                sha256(
                    unique_text.encode("utf-8")
                ).hexdigest()
            )

        vectorstore.add_documents(
            documents=chunks,
            ids=chunk_ids,
        )

        print(
            f"User document ingestion completed: "
            f"{vectorstore._collection.count()} chunks"
        )

        return vectorstore

    # ---------------------------------------------------------
    # 6. LOAD EXISTING DB OR CREATE A NEW ONE
    # ---------------------------------------------------------

    def load_or_create_vector_database(
        self,
        path_name: str,
        vector_name: str,
        collection_name: str = "incantum_company",
        rebuild_on_mismatch: bool = False,
        force_rebuild: bool = False,
    ):
        vector_path = Path(vector_name)
        expected_meta = self.expected_collection_metadata()

        # Reuse the existing database only if chunking/embedding metadata matches and not forced to rebuild
        if vector_path.exists() and any(vector_path.iterdir()):
            vectorstore = Chroma(
                collection_name=collection_name,
                persist_directory=vector_name,
                embedding_function=self.embeddings,
            )

            count = vectorstore._collection.count()
            if force_rebuild:
                if count > 0:
                    print(f"Force rebuilding collection '{collection_name}'...")
                    vectorstore.delete_collection()
                return self.pdf_to_vector_database(
                    path_name=path_name,
                    vector_name=vector_name,
                    collection_name=collection_name,
                )

            stored_meta = dict(vectorstore._collection.metadata or {})
            mismatches = {
                key: (expected_val, stored_meta.get(key))
                for key, expected_val in expected_meta.items()
                if stored_meta.get(key) != expected_val
            }

            if count > 0 and not mismatches:
                print(
                    f"Existing vector database verified "
                    f"({count} chunks, variant={self.chunker_variant})."
                )
                return vectorstore

            if count > 0 and mismatches:
                if not rebuild_on_mismatch:
                    raise ValueError(
                        f"Existing collection '{collection_name}' in '{vector_name}' "
                        f"does not match requested chunking settings: {mismatches}"
                    )
                print(
                    f"Collection '{collection_name}' metadata mismatch {mismatches}; "
                    "rebuilding collection..."
                )
                vectorstore.delete_collection()

        # Otherwise build it from the PDF folder
        print(f"Building vector database (variant={self.chunker_variant})...")

        return self.pdf_to_vector_database(
            path_name=path_name,
            vector_name=vector_name,
            collection_name=collection_name,
        )