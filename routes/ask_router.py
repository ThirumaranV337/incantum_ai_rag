from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from threading import Lock
import time

from fastapi import APIRouter, Header, HTTPException, Query, Request, status

from logger.logger import logging
from model.ask_router_models import replay

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ask", tags=["ask"])


@dataclass(frozen=True)
class IdempotencyEntry:
    question_hash: str
    response: replay
    created_at: float


class IdempotencyStore:
    """Thread-safe bounded TTL store for idempotent POST /ask/ responses."""

    def __init__(self, ttl_seconds: float = 300.0, max_size: int = 1000) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_size = max_size
        self._entries: OrderedDict[str, IdempotencyEntry] = OrderedDict()
        self._lock = Lock()

    def _prune_expired(self, now: float) -> None:
        expired_keys = [
            key
            for key, entry in self._entries.items()
            if (now - entry.created_at) > self._ttl_seconds
        ]
        for key in expired_keys:
            self._entries.pop(key, None)

    def get(self, key: str, question_hash: str) -> tuple[str, replay | None]:
        """Look up an idempotency key and classify as hit, mismatch, or miss."""
        now = time.monotonic()
        with self._lock:
            self._prune_expired(now)
            entry = self._entries.get(key)
            if entry is None:
                return "miss", None
            if entry.question_hash != question_hash:
                return "mismatch", None
            self._entries.move_to_end(key)
            return "hit", entry.response

    def set(self, key: str, question_hash: str, response: replay) -> None:
        """Store an idempotent response, evicting oldest entries past max_size."""
        now = time.monotonic()
        with self._lock:
            self._prune_expired(now)
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = IdempotencyEntry(
                question_hash=question_hash,
                response=response,
                created_at=now,
            )
            while len(self._entries) > self._max_size:
                self._entries.popitem(last=False)


_default_idempotency_store = IdempotencyStore()


@router.post("/", response_model=replay)
async def ask_question(
    request: Request,
    question: str | None = Query(None, description="Ask any question about our company"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> replay:
    """Retrieve relevant company document chunks and return request_id and status code."""
    request_id = getattr(request.state, "request_id", None)
    if not request_id:
        logger.error("Missing request_id on request.state in /ask/")
        raise HTTPException(status_code=500, detail="Missing request ID")

    if not question or not question.strip():
        logger.warning("request_id=%s invalid empty question", request_id)
        raise HTTPException(status_code=422, detail="Question must not be empty")

    clean_key = idempotency_key.strip() if idempotency_key and idempotency_key.strip() else None
    normalized_question = " ".join(question.strip().split())
    question_hash = sha256(normalized_question.encode("utf-8")).hexdigest()
    store: IdempotencyStore = (
        getattr(request.app.state, "idempotency_store", None) or _default_idempotency_store
    )

    if clean_key is not None:
        lookup_status, cached_response = store.get(clean_key, question_hash)
        if lookup_status == "mismatch":
            logger.warning("request_id=%s idempotency_key conflict", request_id)
            raise HTTPException(
                status_code=409,
                detail="Idempotency-Key already used with a different question",
            )
        if lookup_status == "hit" and cached_response is not None:
            logger.info(
                "request_id=%s idempotent replay hit cached_request_id=%s",
                request_id,
                cached_response.request_id,
            )
            return cached_response

    logger.info("request_id=%s processing /ask/ question_len=%d", request_id, len(question))

    vectorstore = request.app.state.vectorstore
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    documents = retriever.invoke(question)
    logger.info("request_id=%s retrieved_count=%d", request_id, len(documents))

    result = replay(request_id=request_id, status_code=status.HTTP_200_OK)
    if clean_key is not None:
        store.set(clean_key, question_hash, result)

    return result