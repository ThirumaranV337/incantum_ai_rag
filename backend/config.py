import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel

AppEnv = Literal["dev", "prod"]
ChunkerVariant = Literal["recursive_only", "header_only", "combined"]

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"


class AppSettings(BaseModel):
    """Runtime settings separated by environment (dev vs prod)."""

    env: AppEnv = "dev"
    chunker_variant: ChunkerVariant = "combined"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    retriever_k: int = 5
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    pdf_dir: Path = BASE_DIR / "knowledge"
    vector_db_path: Path
    collection_name: str
    database_url: str
    rebuild_on_mismatch: bool = False


def get_settings(
    env: AppEnv | None = None,
    chunker_variant: ChunkerVariant | None = None,
    vector_db_path: Path | None = None,
    collection_name: str | None = None,
) -> AppSettings:
    """Resolve settings from environment variables with safe dev/prod defaults."""
    load_dotenv(BASE_DIR / ".env", override=False)

    raw_env = (env or os.getenv("APP_ENV", "dev")).strip().lower()
    resolved_env: AppEnv = "prod" if raw_env in ("prod", "production") else "dev"

    env_file = BASE_DIR / f".env.{resolved_env}"
    if env_file.exists():
        load_dotenv(env_file, override=False)

    raw_variant = (chunker_variant or os.getenv("CHUNKER_VARIANT", "combined")).strip().lower()
    if raw_variant not in ("recursive_only", "header_only", "combined"):
        raise ValueError(f"Unsupported CHUNKER_VARIANT: {raw_variant}")
    resolved_variant: ChunkerVariant = raw_variant  # type: ignore[assignment]

    chunk_size = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "150"))
    default_k = "5" if resolved_env == "prod" else "5"
    retriever_k = int(os.getenv("RETRIEVER_K", default_k))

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
        retriever_k=retriever_k,
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        pdf_dir=BASE_DIR / "knowledge",
        vector_db_path=resolved_db_path,
        collection_name=resolved_collection,
        database_url=database_url,
        rebuild_on_mismatch=False,
    )
