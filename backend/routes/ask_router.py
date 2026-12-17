from collections.abc import AsyncIterator
from datetime import timedelta
from hashlib import sha256
import os
import time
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
import tiktoken

from database import get_session, save_trace_spans
from logger.logger import log_stage, logging, redact_text
from model.ask_router_models import SSEDoneEvent, SSEErrorEvent, SSESourcesEvent, SSETokenEvent, replay
from model.idempotency_models import IdempotencyRecord, utcnow
from model.trace_models import TraceSpanRecord, estimate_llm_cost_usd
from rag_components.hybrid_reranker import HybridReranker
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
        embed_model = getattr(settings, "embedding_model", "sentence-transformers/all-mpnet-base-v2")
        reranker_model = getattr(settings, "reranker_model", "cross-encoder/ms-marco-MiniLM-L-12-v2")
        reranker = getattr(request.app.state, "reranker", None)
        stage_timings = {"embed_ms": 0.0, "retrieve_ms": 0.0, "rerank_ms": 0.0}

        if isinstance(reranker, HybridReranker):
            documents, stage_timings = await run_in_threadpool(
                reranker.retrieve_with_timings,
                question,
                retrieval_mode,
                candidate_k,
                retriever_k,
            )
        elif reranker is not None:
            t_ret = time.perf_counter()
            if retrieval_mode == "dense_rerank":
                documents = await run_in_threadpool(reranker.retrieve_dense_and_rerank, question, candidate_k, retriever_k)
            elif retrieval_mode == "hybrid":
                documents = await run_in_threadpool(reranker.retrieve_hybrid, question, retriever_k)
            else:
                documents = await run_in_threadpool(reranker.retrieve_and_rerank, question, candidate_k, retriever_k)
            stage_timings["rerank_ms" if "rerank" in retrieval_mode else "retrieve_ms"] = round(
                (time.perf_counter() - t_ret) * 1000, 2
            )
        else:
            t_ret = time.perf_counter()
            retriever = vectorstore.as_retriever(search_kwargs={"k": retriever_k})
            documents = await run_in_threadpool(retriever.invoke, question)
            stage_timings["retrieve_ms"] = round((time.perf_counter() - t_ret) * 1000, 2)

        redacted_q = redact_text(normalized_question)[:120]
        retrieve_model = "chroma+bm25_rrf" if retrieval_mode in ("hybrid", "hybrid_rerank") else "chroma_dense"
        pending_spans: list[TraceSpanRecord] = [
            TraceSpanRecord(
                request_id=request_id,
                stage="embed",
                model=embed_model,
                duration_ms=stage_timings["embed_ms"],
                outcome="ok",
                redacted_input=redacted_q,
            ),
            TraceSpanRecord(
                request_id=request_id,
                stage="retrieve",
                model=retrieve_model,
                duration_ms=stage_timings["retrieve_ms"],
                outcome="ok",
                redacted_input=redacted_q,
                metadata_json={"retrieved_count": len(documents), "retrieval_mode": retrieval_mode},
            ),
        ]
        log_stage(logger, request_id=request_id, stage="embed", duration_ms=stage_timings["embed_ms"], outcome="ok", model=embed_model)
        log_stage(
            logger,
            request_id=request_id,
            stage="retrieve",
            duration_ms=stage_timings["retrieve_ms"],
            outcome="ok",
            message=f"retrieved_count={len(documents)}",
            model=retrieve_model,
        )
        if retrieval_mode in ("dense_rerank", "hybrid_rerank") or stage_timings["rerank_ms"] > 0:
            pending_spans.append(
                TraceSpanRecord(
                    request_id=request_id,
                    stage="rerank",
                    model=reranker_model,
                    duration_ms=stage_timings["rerank_ms"],
                    outcome="ok",
                    redacted_input=redacted_q,
                    metadata_json={"kept": len(documents), "candidate_k": candidate_k},
                )
            )
            log_stage(
                logger,
                request_id=request_id,
                stage="rerank",
                duration_ms=stage_timings["rerank_ms"],
                outcome="ok",
                model=reranker_model,
                kept=len(documents),
            )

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
        gen_start = time.perf_counter()
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        try:
            yield _format_sse(
                "sources",
                SSESourcesEvent(request_id=request_id, sources=sources),
            )

            async for chunk in llm.astream(messages):
                usage = getattr(chunk, "usage_metadata", None) or {}
                if not usage:
                    meta = getattr(chunk, "response_metadata", None) or {}
                    usage = meta.get("token_usage") or meta.get("usage") or {}
                if isinstance(usage, dict) and usage:
                    prompt_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or prompt_tokens)
                    completion_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or completion_tokens)
                    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
                token = _extract_chunk_text(chunk)
                if token:
                    answer_parts.append(token)
                    yield _format_sse(
                        "token",
                        SSETokenEvent(request_id=request_id, content=token),
                    )

            gen_ms = round((time.perf_counter() - gen_start) * 1000, 2)
            answer_text = "".join(answer_parts)
            if total_tokens == 0:
                prompt_text = " ".join(str(getattr(m, "content", "")) for m in messages)
                try:
                    enc = tiktoken.get_encoding("cl100k_base")
                    prompt_tokens = len(enc.encode(prompt_text))
                    completion_tokens = len(enc.encode(answer_text))
                except Exception:
                    prompt_tokens = max(1, len(prompt_text) // 4) if prompt_text else 0
                    completion_tokens = max(1, len(answer_text) // 4) if answer_text else 0
                total_tokens = prompt_tokens + completion_tokens
            est_cost = estimate_llm_cost_usd(GROQ_MODEL, prompt_tokens, completion_tokens)

            result = replay(
                request_id=request_id,
                status_code=status.HTTP_200_OK,
                answer=answer_text,
                sources=sources,
            )
            if clean_key is not None:
                complete_key(session, clean_key, result)

            pending_spans.append(
                TraceSpanRecord(
                    request_id=request_id,
                    stage="generate",
                    model=GROQ_MODEL,
                    duration_ms=gen_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    estimated_cost_usd=est_cost,
                    outcome="ok",
                    redacted_input=redacted_q,
                )
            )
            try:
                save_trace_spans(session, pending_spans)
            except Exception:
                logger.exception("request_id=%s failed saving trace spans", request_id)

            completed = True
            log_stage(
                logger,
                request_id=request_id,
                stage="generate",
                duration_ms=gen_ms,
                outcome="ok",
                message=f"completed /ask/ stream answer_len={len(result.answer)}",
                model=GROQ_MODEL,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                cost_usd=est_cost,
            )
            yield _format_sse(
                "done",
                SSEDoneEvent(request_id=request_id, status_code=status.HTTP_200_OK),
            )
        except Exception:
            gen_ms = round((time.perf_counter() - gen_start) * 1000, 2)
            log_stage(
                logger,
                request_id=request_id,
                stage="generate",
                duration_ms=gen_ms,
                outcome="error",
                message="streaming failed in /ask/",
                level=logging.ERROR,
                model=GROQ_MODEL,
            )
            pending_spans.append(
                TraceSpanRecord(
                    request_id=request_id,
                    stage="generate",
                    model=GROQ_MODEL,
                    duration_ms=gen_ms,
                    outcome="error",
                    redacted_input=redacted_q,
                )
            )
            try:
                save_trace_spans(session, pending_spans)
            except Exception:
                pass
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