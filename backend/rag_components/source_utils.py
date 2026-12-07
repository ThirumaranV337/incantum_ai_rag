from pathlib import Path
from typing import Any

from model.sources_models import SourceChunk, SourceDocumentSummary

DEFAULT_SNIPPET_LIMIT = 240


def _resolve_file_name(metadata: dict[str, Any]) -> str:
    """Return a clean file name from chunk metadata without exposing host paths."""
    raw_name = metadata.get("file_name")
    if isinstance(raw_name, str) and raw_name.strip():
        return Path(raw_name.strip()).name

    raw_source = metadata.get("source") or metadata.get("file_path")
    if isinstance(raw_source, str) and raw_source.strip():
        return Path(raw_source.strip()).name

    return "unknown"


def _resolve_page_number(metadata: dict[str, Any]) -> int | None:
    """Convert 0-based loader page metadata into a 1-based page number."""
    raw_page = metadata.get("page")
    if isinstance(raw_page, int) and not isinstance(raw_page, bool) and raw_page >= 0:
        return raw_page + 1
    return None


def _resolve_positive_int(value: Any) -> int | None:
    """Return a positive integer if valid, otherwise None."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    return None


def _resolve_section(metadata: dict[str, Any]) -> str | None:
    """Join markdown header metadata fields into a readable section breadcrumb."""
    parts: list[str] = []
    for key in ("Header 1", "Header 2", "Header 3"):
        val = metadata.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    return " > ".join(parts) if parts else None


def _build_snippet(content: str, limit: int = DEFAULT_SNIPPET_LIMIT) -> str:
    """Normalize whitespace and truncate chunk text to a concise preview snippet."""
    normalized = " ".join((content or "").split())
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[: limit - 3].rstrip()}..."


def build_source_chunk(
    content: str,
    metadata: dict[str, Any] | None,
    rank: int,
    snippet_limit: int = DEFAULT_SNIPPET_LIMIT,
) -> SourceChunk:
    """Construct a sanitized SourceChunk from raw document text and metadata."""
    meta = metadata or {}
    raw_type = meta.get("file_type")
    file_type = raw_type.strip() if isinstance(raw_type, str) and raw_type.strip() else "pdf"
    raw_title = meta.get("title")
    title = raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else None

    return SourceChunk(
        rank=rank,
        file_name=_resolve_file_name(meta),
        file_type=file_type,
        title=title,
        page=_resolve_page_number(meta),
        total_pages=_resolve_positive_int(meta.get("total_pages")),
        section=_resolve_section(meta),
        snippet=_build_snippet(content, limit=snippet_limit),
    )


def extract_sources_from_documents(documents: list[Any]) -> list[SourceChunk]:
    """Convert retrieved LangChain Document objects into SourceChunk schemas."""
    return [
        build_source_chunk(
            content=getattr(doc, "page_content", "") or "",
            metadata=getattr(doc, "metadata", None),
            rank=idx,
        )
        for idx, doc in enumerate(documents, start=1)
    ]


def summarize_collection_sources(metadatas: list[dict[str, Any] | None]) -> list[SourceDocumentSummary]:
    """Aggregate Chroma collection metadata records into per-document summaries."""
    grouped: dict[str, dict[str, Any]] = {}

    for raw_meta in metadatas:
        meta = raw_meta or {}
        file_name = _resolve_file_name(meta)
        entry = grouped.get(file_name)
        if entry is None:
            raw_type = meta.get("file_type")
            raw_title = meta.get("title")
            entry = {
                "file_name": file_name,
                "file_type": raw_type.strip() if isinstance(raw_type, str) and raw_type.strip() else "pdf",
                "title": raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else None,
                "total_pages": _resolve_positive_int(meta.get("total_pages")),
                "chunk_count": 0,
                "pages": set(),
            }
            grouped[file_name] = entry

        entry["chunk_count"] += 1
        page = _resolve_page_number(meta)
        if page is not None:
            entry["pages"].add(page)

    return [
        SourceDocumentSummary(
            file_name=item["file_name"],
            file_type=item["file_type"],
            title=item["title"],
            total_pages=item["total_pages"],
            chunk_count=item["chunk_count"],
            pages_indexed=sorted(item["pages"]),
        )
        for item in sorted(grouped.values(), key=lambda x: x["file_name"])
    ]


def filter_collection_chunks(
    documents: list[str | None],
    metadatas: list[dict[str, Any] | None],
    file_name: str,
    page: int | None = None,
    limit: int = 20,
    offset: int = 0,
) -> tuple[bool, int, list[SourceChunk]]:
    """Filter, sort, and paginate chunks for a specific source document."""
    matched_records: list[tuple[int, int, str, dict[str, Any]]] = []
    file_exists = False

    for raw_doc, raw_meta in zip(documents, metadatas):
        meta = raw_meta or {}
        if _resolve_file_name(meta) != file_name:
            continue

        file_exists = True
        resolved_page = _resolve_page_number(meta)
        if page is not None and resolved_page != page:
            continue

        raw_start = meta.get("start_index")
        start_index = raw_start if isinstance(raw_start, int) and not isinstance(raw_start, bool) else 0
        matched_records.append((resolved_page or 0, start_index, raw_doc or "", meta))

    matched_records.sort(key=lambda item: (item[0], item[1]))
    total_chunks = len(matched_records)
    sliced = matched_records[offset : offset + limit]

    chunks = [
        build_source_chunk(content=doc_text, metadata=meta, rank=offset + idx)
        for idx, (_p, _s, doc_text, meta) in enumerate(sliced, start=1)
    ]
    return file_exists, total_chunks, chunks
