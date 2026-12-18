import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel

AppEnv = Literal["dev", "prod"]
ChunkerVariant = Literal["recursive_only", "header_only", "combined"]
RetrievalMode = Literal["dense", "bi_encoder", "hybrid", "dense_rerank", "hybrid_rerank"]

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"


class AppSettings(BaseModel):
    """Runtime settings separated by environment (dev vs prod)."""

    env: AppEnv = "dev"
    chunker_variant: ChunkerVariant = "combined"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    retrieval_mode: RetrievalMode = "hybrid_rerank"
    candidate_k: int = 30
    retriever_k: int = 8
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    reranker_model: str = DEFAULT_RERANKER_MODEL
    pdf_dir: Path = BASE_DIR / "knowledge"
    vector_db_path: Path
    collection_name: str
    database_url: str
    rebuild_on_mismatch: bool = False
    rebuild_on_startup: bool = False


def get_settings(
    env: AppEnv | None = None,
    chunker_variant: ChunkerVariant | None = None,
    vector_db_path: Path | None = None,
    collection_name: str | None = None,
) -> AppSettings:
    """Resolve settings from environment variables with safe dev/prod defaults."""
    load_dotenv(BASE_DIR / ".env", override=False)

    raw_env = (env if env is not None else os.getenv("APP_ENV", "dev")).strip().lower()
    resolved_env: AppEnv = "prod" if raw_env in ("prod", "production") else "dev"

    env_file = BASE_DIR / f".env.{resolved_env}"
    if env_file.exists():
        load_dotenv(env_file, override=False)

    raw_variant = (chunker_variant if chunker_variant is not None else os.getenv("CHUNKER_VARIANT", "combined")).strip().lower()
    if raw_variant not in ("recursive_only", "header_only", "combined"):
        raise ValueError(f"Unsupported CHUNKER_VARIANT: {raw_variant}")
    resolved_variant: ChunkerVariant = raw_variant  # type: ignore[assignment]

    chunk_size = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "150"))
    raw_retrieval_mode = os.getenv("RETRIEVAL_MODE", "hybrid_rerank").strip().lower()
    if raw_retrieval_mode not in ("dense", "bi_encoder", "hybrid", "dense_rerank", "hybrid_rerank"):
        raise ValueError(f"Unsupported RETRIEVAL_MODE: {raw_retrieval_mode}")
    retrieval_mode: RetrievalMode = raw_retrieval_mode  # type: ignore[assignment]
    candidate_k = int(os.getenv("CANDIDATE_K", "30"))
    retriever_k = int(os.getenv("RETRIEVER_K", "8"))
    reranker_model = os.getenv("RERANKER_MODEL", DEFAULT_RERANKER_MODEL).strip() or DEFAULT_RERANKER_MODEL
    rebuild_on_mismatch = os.getenv("REBUILD_ON_MISMATCH", "false").strip().lower() in ("1", "true", "yes")
    rebuild_on_startup = os.getenv("REBUILD_ON_STARTUP", "false").strip().lower() in ("1", "true", "yes")

    raw_db_path = (os.getenv("VECTOR_DB_PATH", "") if vector_db_path is None else str(vector_db_path)).strip()
    if raw_db_path:
        resolved_db_path = Path(raw_db_path)
        if not resolved_db_path.is_absolute():
            resolved_db_path = (BASE_DIR / resolved_db_path).resolve()
    elif resolved_env == "prod":
        resolved_db_path = BASE_DIR / "vector_db" / "prod" / "incantum_company"
    else:
        resolved_db_path = BASE_DIR / "vector_db" / "dev" / resolved_variant

    raw_collection = (os.getenv("COLLECTION_NAME", "") if collection_name is None else collection_name).strip()
    if raw_collection:
        resolved_collection = raw_collection
    elif resolved_env == "prod":
        resolved_collection = "incantum_company"
    else:
        resolved_collection = f"incantum_company_dev_{resolved_variant}"

    if resolved_env == "prod":
        database_url = (
            os.getenv("DATABASE_URL", "").strip()
            or f"sqlite:///{(BASE_DIR / 'data' / 'idempotency.db').as_posix()}"
        )
    else:
        database_url = (
            os.getenv("DEV_DATABASE_URL", "").strip()
            or f"sqlite:///{(BASE_DIR / 'data' / 'dev_idempotency.db').as_posix()}"
        )

    return AppSettings(
        env=resolved_env,
        chunker_variant=resolved_variant,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        retrieval_mode=retrieval_mode,
        candidate_k=candidate_k,
        retriever_k=retriever_k,
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        reranker_model=reranker_model,
        pdf_dir=BASE_DIR / "knowledge",
        vector_db_path=resolved_db_path,
        collection_name=resolved_collection,
        database_url=database_url,
        rebuild_on_mismatch=rebuild_on_mismatch,
        rebuild_on_startup=rebuild_on_startup,
    )
