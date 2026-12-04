from pathlib import Path
from hashlib import sha256

from langchain_core.documents import Document
from langchain_pymupdf4llm import PyMuPDF4LLMLoader

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


class DocumentIngestion:
    """
    Complete PDF ingestion pipeline:

    PDF
      -> LangChain Documents
      -> Markdown Header Splitting
      -> Recursive Chunking
      -> HuggingFace Embeddings
      -> ChromaDB
    """

    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-mpnet-base-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        device: str = "cpu",
    ):

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Initialize embedding model only once
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={
                "device": device
            },
            encode_kwargs={
                "normalize_embeddings": True
            }
        )

        # Markdown heading configuration
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "Header 1"),
                ("##", "Header 2"),
                ("###", "Header 3"),
            ],
            strip_headers=False,
        )

        # Recursive chunking configuration
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            add_start_index=True,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ],
        )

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

        header_chunks = []

        # First preserve Markdown heading structure
        for document in documents:

            split_docs = self.markdown_splitter.split_text(
                document.page_content
            )

            # Restore original PDF metadata
            for split_doc in split_docs:

                split_doc.metadata.update(
                    document.metadata
                )

            header_chunks.extend(split_docs)

        # Then control the chunk size
        final_chunks = self.text_splitter.split_documents(
            header_chunks
        )

        # Remove empty chunks
        final_chunks = [
            chunk
            for chunk in final_chunks
            if chunk.page_content.strip()
        ]

        print(f"Total chunks created: {len(final_chunks)}")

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

        # Initialize persistent ChromaDB
        vectorstore = Chroma(
            collection_name=collection_name,
            persist_directory=vector_name,
            embedding_function=self.embeddings,
        )

        # Generate deterministic IDs to avoid
        # inserting duplicate chunks on reruns
        chunk_ids = []

        for index, chunk in enumerate(chunks):

            unique_text = (
                f"{chunk.metadata.get('source', '')}"
                f"{chunk.metadata.get('page', '')}"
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
    ):
        vector_path = Path(vector_name)

        # Reuse the existing database if it already has data
        if vector_path.exists() and any(vector_path.iterdir()):
            vectorstore = Chroma(
                collection_name=collection_name,
                persist_directory=vector_name,
                embedding_function=self.embeddings,
            )

            count = vectorstore._collection.count()

            if count > 0:
                print(
                    f"Existing vector database found "
                    f"({count} chunks). Skipping ingestion."
                )
                return vectorstore

        # Otherwise build it from the PDF folder
        print("No usable vector database found. Creating a new one...")

        return self.pdf_to_vector_database(
            path_name=path_name,
            vector_name=vector_name,
            collection_name=collection_name,
        )