from threading import Lock
from types import SimpleNamespace
from typing import Any

from langchain_core.tools import tool

from config import AppSettings, get_settings
from rag_components.data_ingestion import DocumentIngestion
from rag_components.hybrid_reranker import HybridReranker
from rag_components.source_utils import (
    _resolve_file_name,
    _resolve_page_number,
    _resolve_section,
)

_backend_lock = Lock()
_cached_backend: tuple[AppSettings, Any, HybridReranker | None] | None = None

MIN_DOCUMENT_PAGE = 1
MAX_DOCUMENT_PAGE = 30


def configure_search_backend(
    vectorstore: Any,
    reranker: HybridReranker | None = None,
    settings: AppSettings | None = None,
) -> None:
    """Inject a preloaded vectorstore and optional reranker for search_docs."""
    global _cached_backend
    resolved_settings = settings or get_settings()
    with _backend_lock:
        _cached_backend = (resolved_settings, vectorstore, reranker)


def reset_search_backend() -> None:
    """Clear the cached vectorstore/reranker singleton so it reloads on next call."""
    global _cached_backend
    with _backend_lock:
        _cached_backend = None


def _get_search_backend() -> tuple[AppSettings, Any, HybridReranker | None]:
    """Lazily initialize and cache DocumentIngestion vectorstore and HybridReranker."""
    global _cached_backend
    if _cached_backend is not None:
        return _cached_backend

    with _backend_lock:
        if _cached_backend is not None:
            return _cached_backend

        settings = get_settings()
        ingestion = DocumentIngestion(
            embedding_model=settings.embedding_model,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            device="cpu",
            chunker_variant=settings.chunker_variant,
        )
        vectorstore = ingestion.load_or_create_vector_database(
            path_name=str(settings.pdf_dir),
            vector_name=str(settings.vector_db_path),
            collection_name=settings.collection_name,
            rebuild_on_mismatch=settings.rebuild_on_mismatch or settings.rebuild_on_startup,
            force_rebuild=settings.rebuild_on_startup,
        )
        reranker = (
            HybridReranker(
                vectorstore=vectorstore,
                reranker_model=(
                    settings.reranker_model
                    if settings.retrieval_mode in ("dense_rerank", "hybrid_rerank")
                    else None
                ),
            )
            if settings.retrieval_mode in ("hybrid", "dense_rerank", "hybrid_rerank")
            else None
        )
        _cached_backend = (settings, vectorstore, reranker)
        return _cached_backend


def _format_tool_chunk(rank: int, doc: Any) -> str:
    """Format one retrieved chunk with sanitized file name, 1-based page number, and section."""
    content = (getattr(doc, "page_content", "") or "").strip()
    metadata = dict(getattr(doc, "metadata", None) or {})
    parts = [f"file={_resolve_file_name(metadata)}"]
    page = _resolve_page_number(metadata)
    if page is not None:
        parts.append(f"page={page}")
    section = _resolve_section(metadata)
    if section:
        parts.append(f"section={section}")
    return f"[Chunk {rank} ({', '.join(parts)})]\n{content}"


@tool("search_docs", parse_docstring=True)
def search_docs(query: str) -> str:
    """Search Incantum AI company documents and return the top chunks with page numbers.

    Args:
        query: Natural-language search query about Incantum AI policies, products, or operations.

    Returns:
        Formatted text containing the top matching document chunks, filenames, and 1-based page numbers.
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return "Query must not be empty."

    settings, vectorstore, reranker = _get_search_backend()
    if reranker is not None:
        documents, _timings = reranker.retrieve_with_timings(
            query=cleaned_query,
            retrieval_mode=settings.retrieval_mode,
            candidate_k=settings.candidate_k,
            top_k=settings.retriever_k,
        )
    else:
        documents = vectorstore.similarity_search(cleaned_query, k=settings.retriever_k)

    if not documents:
        return "No matching document chunks found."

    return "\n\n".join(
        _format_tool_chunk(rank, doc)
        for rank, doc in enumerate(documents, start=1)
    )


@tool("get_document", parse_docstring=True)
def get_document(page: int) -> str:
    """Retrieve all document chunks for a single 1-based page number in reading order.

    Args:
        page: 1-based page number of the company document to retrieve.

    Returns:
        Formatted text containing all ordered chunks on the requested page, filenames, and page numbers.
    """
    if isinstance(page, bool) or page < MIN_DOCUMENT_PAGE or page > MAX_DOCUMENT_PAGE:
        return f"Page number must be between {MIN_DOCUMENT_PAGE} and {MAX_DOCUMENT_PAGE}."

    _settings, vectorstore, _reranker = _get_search_backend()
    raw = vectorstore._collection.get(
        where={"page": page - 1},
        include=["documents", "metadatas"],
    )
    raw_docs = (raw or {}).get("documents") or []
    raw_metas = (raw or {}).get("metadatas") or []

    matched: list[tuple[int, int, str, dict[str, Any]]] = []
    for idx, (doc_text, raw_meta) in enumerate(zip(raw_docs, raw_metas)):
        meta = dict(raw_meta or {})
        if _resolve_page_number(meta) != page:
            continue
        raw_start = meta.get("start_index")
        start_index = raw_start if isinstance(raw_start, int) and not isinstance(raw_start, bool) else 0
        matched.append((start_index, idx, doc_text or "", meta))

    if not matched:
        return f"No content found for page {page}."

    matched.sort(key=lambda item: (item[0], item[1]))
    return "\n\n".join(
        _format_tool_chunk(rank, SimpleNamespace(page_content=doc_text, metadata=meta))
        for rank, (_start, _idx, doc_text, meta) in enumerate(matched, start=1)
    )
