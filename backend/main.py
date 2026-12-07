import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from database import init_db, purge_expired
from logger.logger import logging
from model.health_models import HealthResponse
from rag_components.data_ingestion import DocumentIngestion
from routes.ask_router import router as ask_router
from routes.sources_router import router as sources_router

logger = logging.getLogger(__name__)##used to add the cureent file name safely to the logging


BASE_DIR = Path(__file__).resolve().parent##getting the correct location for the vector data storage 

STATIC_DIR = BASE_DIR / "static"

# Folder containing the PDF(s) to ingest
PDF_DIR = BASE_DIR / "knowledge"

VECTOR_DB_PATH = BASE_DIR / "vector_db" / "incantum_company"

COLLECTION_NAME = "incantum_company"


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("\nStarting Incantum AI RAG application...")

    # Create the idempotency table in Postgres (if missing) and
    # remove expired keys left over from earlier runs
    init_db()
    purge_expired()

    # Initialize ingestion pipeline
    ingestion = DocumentIngestion(
        embedding_model="sentence-transformers/all-mpnet-base-v2",
        chunk_size=1000,
        chunk_overlap=150,
        device="cpu"
    )

    # Load the existing vector DB if it has data, otherwise build a new one
    vectorstore = ingestion.load_or_create_vector_database(
        path_name=str(PDF_DIR),
        vector_name=str(VECTOR_DB_PATH),
        collection_name=COLLECTION_NAME,
    )

    # Make vectorstore accessible throughout the application
    app.state.vectorstore = vectorstore

    print(
        f"Total vectors stored: "
        f"{vectorstore._collection.count()}"
    )

    print(f"Vector database: {VECTOR_DB_PATH}")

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

raw_origins = os.getenv("ALLOWED_ORIGINS", "").strip()
allowed_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
cors_kwargs: dict[str, object] = {
    "allow_methods": ["GET", "POST", "OPTIONS"],
    "allow_headers": ["Content-Type", "Idempotency-Key", "X-Request-ID"],
    "expose_headers": ["X-Request-ID"],
}
if allowed_origins:
    cors_kwargs["allow_origins"] = allowed_origins
else:
    cors_kwargs["allow_origins"] = []
    cors_kwargs["allow_origin_regex"] = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"

app.add_middleware(CORSMiddleware, **cors_kwargs)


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
    logger.info(
        "request_id=%s completed method=%s path=%s status_code=%d duration_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.include_router(ask_router)
app.include_router(sources_router)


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

    logger.info("request_id=%s health check ok vector_count=%d", request_id, vector_count)
    return HealthResponse(
        status="ok",
        request_id=request_id,
        vectorstore_ready=True,
        collection=COLLECTION_NAME,
        vector_count=vector_count,
    )