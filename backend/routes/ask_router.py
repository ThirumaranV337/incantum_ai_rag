from collections.abc import AsyncIterator
from datetime import timedelta
from hashlib import sha256
import os
from typing import Any

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlmodel import Session, col

from database import get_session
from logger.logger import logging
from model.ask_router_models import SSEDoneEvent, SSEErrorEvent, SSESourcesEvent, SSETokenEvent, replay
from model.idempotency_models import IdempotencyRecord, utcnow
from rag_components.source_utils import extract_sources_from_documents

load_dotenv(override=True)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ask", tags=["ask"])

IDEMPOTENCY_TTL = timedelta(minutes=5)
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "openai/gpt-oss-120b"


def _format_context(documents: list[Any]) -> str:###converting the retrived doument from the chunks to the clear format to give for the ai 
    """Format retrieved Chroma documents into a context block for the LLM prompt."""
    sections: list[str] = []
    for idx, doc in enumerate(documents, start=1):
        content = getattr(doc, "page_content", "") or ""
        metadata = getattr(doc, "metadata", None) or {}
        meta_parts = [f"{k}={v}" for k, v in metadata.items() if v not in (None, "")]
        header = f"[Chunk {idx}]" if not meta_parts else f"[Chunk {idx} ({', '.join(meta_parts)})]"
        sections.append(f"{header}\n{content}")
    return "\n\n".join(sections)


def _build_messages(question: str, documents: list[Any]) -> list[SystemMessage | HumanMessage]:##building the system prompt for the ai
    """Construct system/user messages grounding the answer in retrieved company context."""
    context = _format_context(documents)
    system_prompt = (
        "You are an assistant for Incantum AI. Answer the user's question based ONLY on the "
        "retrieved company context provided below. If the answer is not present in the context, "
        "state clearly that you do not know based on the available company information and do not "
        "invent facts.\n\n"
        f"Retrieved Company Context:\n{context}"
    )
    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=question),
    ]


def _create_groq_llm() -> ChatOpenAI:##creating the chat completions call to open ai model
    """Instantiate streaming ChatOpenAI configured for Groq's OpenAI-compatible endpoint."""
    api_key = os.getenv("GROQ_API", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="GROQ_API is not configured",
        )

    base_url = os.getenv("GROQ_BASE_URL", DEFAULT_GROQ_BASE_URL).strip() or DEFAULT_GROQ_BASE_URL
    return ChatOpenAI(
        model=GROQ_MODEL,
        base_url=base_url,
        api_key=api_key,  # type: ignore[arg-type]
        streaming=True,
    )


def _extract_chunk_text(chunk: Any) -> str:
    """Extract incremental text content from a streamed LangChain message chunk."""
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type", "text") == "text":
                text_val = item.get("text")
                if isinstance(text_val, str):
                    parts.append(text_val)
        return "".join(parts)
    return ""


def _format_sse(event: str, payload: BaseModel) -> str:##formating the data inot the server sent event 
    """Serialize an event name and Pydantic payload as an SSE frame."""
    return f"event: {event}\ndata: {payload.model_dump_json()}\n\n"


def _sse_headers(request_id: str) -> dict[str, str]:
    """Build standard SSE response headers including X-Request-ID."""
    return {
        "Cache-Control": "no-cache",
        "X-Request-ID": request_id,
    }


async def _replay_stream(cached: replay) -> AsyncIterator[str]:
    """Stream a cached idempotent answer as SSE sources/token/done frames."""
    if cached.sources:
        yield _format_sse("sources", SSESourcesEvent(request_id=cached.request_id, sources=cached.sources))
    if cached.answer:
        yield _format_sse("token", SSETokenEvent(request_id=cached.request_id, content=cached.answer))
    yield _format_sse("done", SSEDoneEvent(request_id=cached.request_id, status_code=cached.status_code))


def claim_key(session: Session, key: str, request_hash: str) -> bool:
    """Atomically reserve the key. True = this request owns it and should do the work."""
    now = utcnow()
    fresh = {
        "request_hash": request_hash,
        "status": "in_progress",
        "response_body": None,
        "created_at": now,
        "expires_at": now + IDEMPOTENCY_TTL,
    }
    stmt = (
        sqlite_insert(IdempotencyRecord)
        .values(key=key, **fresh)
        .on_conflict_do_update(
            index_elements=["key"],
            set_=fresh,
            where=col(IdempotencyRecord.expires_at) < now,  # only take over EXPIRED rows
        )
        .returning(col(IdempotencyRecord.key))
    )
    claimed_key = session.execute(stmt).scalar_one_or_none()
    session.commit()
    return claimed_key is not None


def complete_key(session: Session, key: str, response: replay) -> None:
    """Save the finished response so retries can replay it."""
    record = session.get(IdempotencyRecord, key)
    if record is not None:
        record.status = "completed"
        record.response_body = response.model_dump()
        session.add(record)
        session.commit()


def release_key(session: Session, key: str) -> None:
    """Remove the reservation after a failure so the client can retry."""
    session.rollback()
    record = session.get(IdempotencyRecord, key)
    if record is not None:
        session.delete(record)
        session.commit()


@router.post(
    "/",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}, "description": "Server-Sent Events stream"}},
)
async def ask_question(
    request: Request,
    question: str | None = Query(None, description="Ask any question about our company"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    session: Session = Depends(get_session),
) -> StreamingResponse:
    """Retrieve company document chunks and stream a grounded Groq answer over SSE."""
    request_id = getattr(request.state, "request_id", None)
    if not request_id:
        logger.error("Missing request_id on request.state in /ask/")
        raise HTTPException(status_code=500, detail="Missing request ID")

    if not question or not question.strip():
        logger.warning("request_id=%s invalid empty question", request_id)
        raise HTTPException(status_code=422, detail="Question must not be empty")

    clean_key = idempotency_key.strip() if idempotency_key and idempotency_key.strip() else None
    if clean_key is not None and len(clean_key) > 255:
        logger.warning("request_id=%s idempotency_key too long len=%d", request_id, len(clean_key))
        raise HTTPException(
            status_code=422,
            detail="Idempotency-Key must be at most 255 characters",
        )
    normalized_question = " ".join(question.strip().split())
    question_hash = sha256(normalized_question.encode("utf-8")).hexdigest()

    # ---- 1. Try to claim the key ----
    if clean_key is not None:
        if not claim_key(session, clean_key, question_hash):
            # Someone already owns this key: decide what to do with it
            record = session.get(IdempotencyRecord, clean_key)
            if record is None:
                raise HTTPException(status_code=409, detail="Please retry the request")
            if record.request_hash != question_hash:
                logger.warning("request_id=%s idempotency_key conflict", request_id)
                raise HTTPException(
                    status_code=409,
                    detail="Idempotency-Key already used with a different question",
                )
            if record.status == "completed" and record.response_body is not None:
                logger.info("request_id=%s idempotent replay hit", request_id)
                cached = replay(**record.response_body)
                return StreamingResponse(
                    _replay_stream(cached),
                    media_type="text/event-stream",
                    headers=_sse_headers(request_id),
                )
            raise HTTPException(
                status_code=409,
                detail="A request with this Idempotency-Key is still being processed",
            )

    # ---- 2. Retrieve context and initialize Groq LLM ----
    logger.info("request_id=%s processing /ask/ question_len=%d", request_id, len(question))
    try:
        vectorstore = getattr(request.app.state, "vectorstore", None)
        if vectorstore is None:
            raise HTTPException(status_code=500, detail="Vectorstore not initialized")

        settings = getattr(request.app.state, "settings", None)
        retriever_k = getattr(settings, "retriever_k", 4)
        candidate_k = getattr(settings, "candidate_k", 30)
        retrieval_mode = getattr(settings, "retrieval_mode", "hybrid_rerank")
        reranker = getattr(request.app.state, "reranker", None)
        if reranker is not None:
            if retrieval_mode == "dense_rerank":
                documents = await run_in_threadpool(reranker.retrieve_dense_and_rerank, question, candidate_k, retriever_k)
            elif retrieval_mode == "hybrid":
                documents = await run_in_threadpool(reranker.retrieve_hybrid, question, retriever_k)
            else:
                documents = await run_in_threadpool(reranker.retrieve_and_rerank, question, candidate_k, retriever_k)
        else:
            retriever = vectorstore.as_retriever(search_kwargs={"k": retriever_k})
            documents = await run_in_threadpool(retriever.invoke, question)
        logger.info("request_id=%s retrieved_count=%d", request_id, len(documents))

        sources = extract_sources_from_documents(documents)
        messages = _build_messages(question, documents)
        llm = _create_groq_llm()
    except HTTPException:
        if clean_key is not None:
            try:
                release_key(session, clean_key)
            except Exception:
                logger.exception("request_id=%s failed to release idempotency key", request_id)
        raise
    except Exception as exc:
        logger.exception("request_id=%s failed preparing /ask/ stream", request_id)
        if clean_key is not None:
            try:
                release_key(session, clean_key)
            except Exception:
                logger.exception("request_id=%s failed to release idempotency key", request_id)
        raise HTTPException(status_code=500, detail="Failed to process question") from exc

    # ---- 3. Stream tokens over SSE and persist completed response ----
    async def event_stream() -> AsyncIterator[str]:
        answer_parts: list[str] = []
        completed = False
        released = False
        try:
            yield _format_sse(
                "sources",
                SSESourcesEvent(request_id=request_id, sources=sources),
            )

            async for chunk in llm.astream(messages):
                token = _extract_chunk_text(chunk)
                if token:
                    answer_parts.append(token)
                    yield _format_sse(
                        "token",
                        SSETokenEvent(request_id=request_id, content=token),
                    )

            result = replay(
                request_id=request_id,
                status_code=status.HTTP_200_OK,
                answer="".join(answer_parts),
                sources=sources,
            )
            if clean_key is not None:
                complete_key(session, clean_key, result)

            completed = True
            logger.info("request_id=%s completed /ask/ stream answer_len=%d", request_id, len(result.answer))
            yield _format_sse(
                "done",
                SSEDoneEvent(request_id=request_id, status_code=status.HTTP_200_OK),
            )
        except Exception:
            logger.exception("request_id=%s streaming failed in /ask/", request_id)
            if clean_key is not None and not released:
                try:
                    release_key(session, clean_key)
                    released = True
                except Exception:
                    logger.exception("request_id=%s failed to release idempotency key", request_id)
            yield _format_sse(
                "error",
                SSEErrorEvent(
                    request_id=request_id,
                    detail="LLM streaming failed",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                ),
            )
        finally:
            if not completed and not released and clean_key is not None:
                try:
                    release_key(session, clean_key)
                except Exception:
                    logger.exception("request_id=%s failed to release idempotency key", request_id)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers=_sse_headers(request_id),
    )