import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from slowapi.errors import RateLimitExceeded

from config import get_settings
from database import init_db, purge_expired
from logger.logger import log_stage, logging
from model.health_models import HealthResponse
from rag_components.data_ingestion import DocumentIngestion
from rag_components.hybrid_reranker import HybridReranker
from routes.ask_router import router as ask_router
from routes.feedback_router import router as feedback_router
from routes.rate_limit import limiter, rate_limit_exceeded_handler
from routes.sources_router import router as sources_router
from routes.traces_router import router as traces_router
from tool.rag_tool import configure_search_backend

logger = logging.getLogger(__name__)##used to add the cureent file name safely to the logging

BASE_DIR = Path(__file__).resolve().parent##getting the correct location for the vector data storage
STATIC_DIR = BASE_DIR / "static"
SETTINGS = get_settings()
COLLECTION_NAME = SETTINGS.collection_name


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    print(f"\nStarting Incantum AI RAG application (env={settings.env}, variant={settings.chunker_variant})...")

    # Create the idempotency table (if missing) and
    # remove expired keys left over from earlier runs
    init_db()
    purge_expired()

    # Initialize ingestion pipeline
    ingestion = DocumentIngestion(
        embedding_model=settings.embedding_model,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        device="cpu",
        chunker_variant=settings.chunker_variant,
    )

    # Load the existing vector DB if metadata matches, otherwise build a new one
    vectorstore = ingestion.load_or_create_vector_database(
        path_name=str(settings.pdf_dir),
        vector_name=str(settings.vector_db_path),
        collection_name=settings.collection_name,
        rebuild_on_mismatch=settings.rebuild_on_mismatch or settings.rebuild_on_startup,
        force_rebuild=settings.rebuild_on_startup,
    )

    # Make vectorstore and optional hybrid/dense cross-encoder reranker accessible
    app.state.vectorstore = vectorstore
    app.state.reranker = (
        HybridReranker(
            vectorstore=vectorstore,
            reranker_model=settings.reranker_model if settings.retrieval_mode in ("dense_rerank", "hybrid_rerank") else None,
        )
        if settings.retrieval_mode in ("hybrid", "dense_rerank", "hybrid_rerank")
        else None
    )
    configure_search_backend(vectorstore=vectorstore, reranker=app.state.reranker, settings=settings)

    print(
        f"Total vectors stored: "
        f"{vectorstore._collection.count()}"
    )

    print(f"Vector database: {settings.vector_db_path}")

    yield

    print("\nShutting down Incantum AI RAG application...")


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Incantum AI",
    description="Incantum AI Company RAG API",
    lifespan=lifespan
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)

raw_origins = os.getenv("ALLOWED_ORIGINS", "").strip()
allowed_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=None if allowed_origins else r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Idempotency-Key", "X-Request-ID", "X-API-Key"],
    expose_headers=["X-Request-ID", "Retry-After"],
)


@app.middleware("http")
async def request_id_log_middleware(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    start_time = time.perf_counter()

    logger.info(
        "request_id=%s started method=%s path=%s",
        request_id,
        request.method,
        request.url.path,
    )

    try:
        response = await call_next(request)
    except Exception:
        duration_ms = (time.perf_counter() - start_time) * 1000
        logger.exception(
            "request_id=%s failed method=%s path=%s duration_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            duration_ms,
        )
        raise

    duration_ms = (time.perf_counter() - start_time) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    log_stage(
        logger,
        request_id=request_id,
        stage="http",
        duration_ms=duration_ms,
        outcome="error" if response.status_code >= 500 else "ok",
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
    )
    return response


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.include_router(ask_router)
app.include_router(feedback_router)
app.include_router(sources_router)
app.include_router(traces_router)


@app.get("/")
async def home():
    return {
        "message": "Incantum AI RAG API is running"
    }


@app.get("/ui", response_class=FileResponse, tags=["ui"])
async def chat_ui() -> FileResponse:
    """Serve the simple HTML/CSS streaming chat interface."""
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health_check(request: Request) -> HealthResponse:
    """Return service and ChromaDB vectorstore health status."""
    request_id = getattr(request.state, "request_id", "")
    vectorstore = getattr(request.app.state, "vectorstore", None)

    if vectorstore is None:
        logger.warning("request_id=%s health check failed: vectorstore not initialized", request_id)
        raise HTTPException(status_code=503, detail="Vectorstore not initialized")

    try:
        vector_count = vectorstore._collection.count()
    except Exception as exc:
        logger.exception("request_id=%s health check failed querying vectorstore", request_id)
        raise HTTPException(status_code=503, detail="Vectorstore unavailable") from exc

    active_settings = getattr(request.app.state, "settings", SETTINGS)
    col_name = getattr(getattr(vectorstore, "_collection", None), "name", None)
    resolved_collection = (
        col_name
        if isinstance(col_name, str) and col_name.strip()
        else active_settings.collection_name
    )
    logger.info("request_id=%s health check ok vector_count=%d", request_id, vector_count)
    return HealthResponse(
        status="ok",
        request_id=request_id,
        vectorstore_ready=True,
        collection=resolved_collection,
        vector_count=vector_count,
    )