from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool

from logger.logger import logging
from model.sources_models import SourceDetailResponse, SourcesListResponse
from rag_components.source_utils import (
    filter_collection_chunks,
    summarize_collection_sources,
)
from routes.auth import verify_api_key

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/sources", tags=["sources"], dependencies=[Depends(verify_api_key)])

DEFAULT_COLLECTION_NAME = "incantum_company"


def _get_vectorstore_or_503(request: Request) -> tuple[str, Any, str]:
    """Validate request_id and active Chroma vectorstore on app state."""
    request_id = getattr(request.state, "request_id", "")
    vectorstore = getattr(request.app.state, "vectorstore", None)
    if vectorstore is None:
        logger.warning("request_id=%s sources check failed: vectorstore not initialized", request_id)
        raise HTTPException(status_code=503, detail="Vectorstore not initialized")

    settings = getattr(request.app.state, "settings", None)
    fallback_collection = getattr(settings, "collection_name", DEFAULT_COLLECTION_NAME)
    collection_name = getattr(getattr(vectorstore, "_collection", None), "name", None)
    resolved_collection = (
        collection_name
        if isinstance(collection_name, str) and collection_name.strip()
        else fallback_collection
    )
    return request_id, vectorstore, resolved_collection


@router.get("/", response_model=SourcesListResponse)
async def list_sources(request: Request) -> SourcesListResponse:
    """List indexed knowledge documents and chunk statistics from ChromaDB."""
    request_id, vectorstore, collection_name = _get_vectorstore_or_503(request)

    try:
        result = await run_in_threadpool(
            vectorstore._collection.get,
            include=["metadatas"],
        )
    except Exception as exc:
        logger.exception("request_id=%s failed listing sources from vectorstore", request_id)
        raise HTTPException(status_code=503, detail="Vectorstore unavailable") from exc

    metadatas = (result or {}).get("metadatas") or []
    sources = summarize_collection_sources(metadatas)
    total_chunks = sum(item.chunk_count for item in sources)

    logger.info(
        "request_id=%s listed sources collection=%s total_sources=%d total_chunks=%d",
        request_id,
        collection_name,
        len(sources),
        total_chunks,
    )
    return SourcesListResponse(
        request_id=request_id,
        collection=collection_name,
        total_sources=len(sources),
        total_chunks=total_chunks,
        sources=sources,
    )


@router.get("/{file_name}", response_model=SourceDetailResponse)
async def get_source_chunks(
    request: Request,
    file_name: str,
    page: int | None = Query(default=None, ge=1, description="Optional 1-based page filter"),
    limit: int = Query(default=20, ge=1, le=100, description="Maximum chunks to return"),
    offset: int = Query(default=0, ge=0, description="Number of matching chunks to skip"),
) -> SourceDetailResponse:
    """Return paginated chunk excerpts and metadata for a specific indexed source document."""
    request_id, vectorstore, collection_name = _get_vectorstore_or_503(request)

    clean_name = file_name.strip()
    if not clean_name:
        raise HTTPException(status_code=422, detail="file_name must not be empty")

    try:
        result = await run_in_threadpool(
            vectorstore._collection.get,
            include=["documents", "metadatas"],
        )
    except Exception as exc:
        logger.exception("request_id=%s failed querying source=%s", request_id, clean_name)
        raise HTTPException(status_code=503, detail="Vectorstore unavailable") from exc

    documents = (result or {}).get("documents") or []
    metadatas = (result or {}).get("metadatas") or []
    file_exists, total_chunks, chunks = filter_collection_chunks(
        documents=documents,
        metadatas=metadatas,
        file_name=clean_name,
        page=page,
        limit=limit,
        offset=offset,
    )

    if not file_exists:
        logger.info("request_id=%s source not found file_name=%s", request_id, clean_name)
        raise HTTPException(status_code=404, detail=f"Source '{clean_name}' not found")

    logger.info(
        "request_id=%s fetched source chunks file_name=%s page=%s total_chunks=%d returned=%d",
        request_id,
        clean_name,
        page,
        total_chunks,
        len(chunks),
    )
    return SourceDetailResponse(
        request_id=request_id,
        collection=collection_name,
        file_name=clean_name,
        total_chunks=total_chunks,
        limit=limit,
        offset=offset,
        chunks=chunks,
    )
