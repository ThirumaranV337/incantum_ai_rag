import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel

AppEnv = Literal["dev", "prod"]
ChunkerVariant = Literal["recursive_only", "header_only", "combined"]
RetrievalMode = Literal["dense", "bi_encoder", "hybrid", "dense_rerank", "hybrid_rerank"]

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"
DEFAULT_OPENROUTER_PROVIDER_ORDER: tuple[str, ...] = ("deepinfra", "parasail", "groq", "coreweave")


def build_openrouter_extra_body(
    base_url: str,
    *,
    require_parameters: bool = True,
    reasoning_effort: str | None = None,
) -> dict[str, Any] | None:
    """Return OpenRouter provider-routing options when base_url targets openrouter.ai."""
    if "openrouter.ai" not in base_url.lower():
        return None
    raw_order = os.getenv("OPENROUTER_PROVIDER_ORDER", "").strip()
    providers = (
        [part.strip() for part in raw_order.split(",") if part.strip()]
        if raw_order
        else list(DEFAULT_OPENROUTER_PROVIDER_ORDER)
    )
    extra: dict[str, Any] = {
        "provider": {
            "order": providers,
            "require_parameters": require_parameters,
        }
    }
    if reasoning_effort:
        extra["reasoning"] = {"effort": reasoning_effort}
    return extra

REQUIRED_PROD_ENV_VARS: tuple[str, ...] = (
    "APP_ENV",
    "CHUNKER_VARIANT",
    "RETRIEVAL_MODE",
    "CANDIDATE_K",
    "RETRIEVER_K",
    "RERANKER_MODEL",
    "REBUILD_ON_STARTUP",
    "REBUILD_ON_MISMATCH",
    "DATABASE_URL",
    "API_KEY",
    "GROQ_API",
)


def validate_prod_env(environ: dict[str, str] | None = None) -> None:
    """Fail fast in production when any required environment variable is missing or empty."""
    source = os.environ if environ is None else environ
    missing = [name for name in REQUIRED_PROD_ENV_VARS if not str(source.get(name, "")).strip()]
    if missing:
        raise ValueError(
            "Missing or empty required production environment variable(s): "
            + ", ".join(missing)
        )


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
    answer_cache_enabled: bool = True
    answer_cache_ttl_seconds: int = 3600
    context_token_budget: int = 1200
    online_eval_sample_rate: float = 0.20
    alert_max_error_rate: float = 0.10
    alert_max_p95_ms: float = 5000.0
    alert_max_cost_per_query_usd: float = 0.005
    alert_min_feedback_up_ratio: float = 0.60
    rate_limit_enabled: bool = True
    rate_limit_ask: str = "10/minute"
    enable_calculate_tool: bool = False
    auto_live_eval_enabled: bool = True
    auto_live_eval_judge_model: str = "qwen/qwen3.8-27b"


def get_settings(
    env: AppEnv | None = None,
    chunker_variant: ChunkerVariant | None = None,
    vector_db_path: Path | None = None,
    collection_name: str | None = None,
    strict_prod: bool | None = None,
) -> AppSettings:
    """Resolve settings from environment variables with safe dev defaults and strict prod validation."""
    load_dotenv(BASE_DIR / ".env", override=False)

    raw_env = (env if env is not None else os.getenv("APP_ENV", "dev")).strip().lower()
    resolved_env: AppEnv = "prod" if raw_env in ("prod", "production") else "dev"

    env_file = BASE_DIR / f".env.{resolved_env}"
    if env_file.exists():
        load_dotenv(env_file, override=False)

    enforce_strict = (env is None) if strict_prod is None else strict_prod
    if resolved_env == "prod" and enforce_strict:
        validate_prod_env()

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
    answer_cache_enabled = os.getenv("ANSWER_CACHE_ENABLED", "true").strip().lower() in ("1", "true", "yes")
    answer_cache_ttl_seconds = max(0, int(os.getenv("ANSWER_CACHE_TTL_SECONDS", "3600")))
    context_token_budget = max(0, int(os.getenv("CONTEXT_TOKEN_BUDGET", "1200")))
    online_eval_sample_rate = min(1.0, max(0.0, float(os.getenv("ONLINE_EVAL_SAMPLE_RATE", "0.20"))))
    alert_max_error_rate = float(os.getenv("ALERT_MAX_ERROR_RATE", "0.10"))
    alert_max_p95_ms = float(os.getenv("ALERT_MAX_P95_MS", "5000.0"))
    alert_max_cost_per_query_usd = float(os.getenv("ALERT_MAX_COST_PER_QUERY_USD", "0.005"))
    alert_min_feedback_up_ratio = float(os.getenv("ALERT_MIN_FEEDBACK_UP_RATIO", "0.60"))
    rate_limit_enabled = os.getenv("RATE_LIMIT_ENABLED", "true").strip().lower() in ("1", "true", "yes")
    rate_limit_ask = os.getenv("RATE_LIMIT_ASK", "10/minute").strip() or "10/minute"
    enable_calculate_tool = os.getenv("ENABLE_CALCULATE_TOOL", "false").strip().lower() in ("1", "true", "yes")
    auto_live_eval_enabled = os.getenv("AUTO_LIVE_EVAL_ENABLED", "true").strip().lower() in ("1", "true", "yes")
    auto_live_eval_judge_model = os.getenv("AUTO_LIVE_EVAL_JUDGE_MODEL", "qwen/qwen3.8-27b").strip() or "qwen/qwen3.8-27b"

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
        answer_cache_enabled=answer_cache_enabled,
        answer_cache_ttl_seconds=answer_cache_ttl_seconds,
        context_token_budget=context_token_budget,
        online_eval_sample_rate=online_eval_sample_rate,
        alert_max_error_rate=alert_max_error_rate,
        alert_max_p95_ms=alert_max_p95_ms,
        alert_max_cost_per_query_usd=alert_max_cost_per_query_usd,
        alert_min_feedback_up_ratio=alert_min_feedback_up_ratio,
        rate_limit_enabled=rate_limit_enabled,
        rate_limit_ask=rate_limit_ask,
        enable_calculate_tool=enable_calculate_tool,
        auto_live_eval_enabled=auto_live_eval_enabled,
        auto_live_eval_judge_model=auto_live_eval_judge_model,
    )
