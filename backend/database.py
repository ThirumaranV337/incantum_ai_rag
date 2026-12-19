from pathlib import Path

from typing import Any

from dotenv import load_dotenv
from sqlalchemy import delete, event
from sqlmodel import Session, SQLModel, col, create_engine

from config import get_settings
from model.idempotency_models import IdempotencyRecord, utcnow
from model.trace_models import (
    AnswerCacheRecord,
    FeedbackRecord,
    OnlineEvalRecord,
    TraceSpanRecord,
)

load_dotenv(override=True)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "idempotency.db"


def _resolve_sqlite_url(raw_url: str) -> str:
    """Resolve a SQLite DATABASE_URL and ensure its parent directory exists."""
    cleaned = raw_url.strip().strip('"').strip("'")
    if not cleaned.startswith("sqlite"):
        DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"

    if cleaned == "sqlite:///:memory:":
        return cleaned

    if cleaned.startswith("sqlite:///"):
        raw_path = cleaned[len("sqlite:///"):]
        db_path = Path(raw_path)
        if not db_path.is_absolute():
            db_path = (BASE_DIR / db_path).resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_path.as_posix()}"

    return cleaned


DATABASE_URL = _resolve_sqlite_url(get_settings().database_url)

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)


@event.listens_for(engine, "connect")###used to allow  the multiple user to access the data base at the same time 
def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")##it make the seprate data base temporarly and store it 
    cursor.execute("PRAGMA busy_timeout=5000")##after this millisecond allow the another user to access the data base
    cursor.close()


def init_db() -> None:
    """Create tables (idempotency_records, trace_spans, feedback_records, answer_cache, online_eval_samples) if missing."""
    _ = (TraceSpanRecord, FeedbackRecord, AnswerCacheRecord, OnlineEvalRecord)
    SQLModel.metadata.create_all(engine)


def save_trace_spans(session: Any, spans: list[TraceSpanRecord]) -> None:
    """Persist per-stage trace spans cleanly when backed by a real SQLModel Session."""
    if not spans or not hasattr(session, "add_all") or not hasattr(session, "commit"):
        return
    session.add_all(spans)
    session.commit()


def purge_expired() -> None:
    """Delete expired idempotency and answer-cache rows so SQLite stays bounded."""
    now = utcnow()
    with Session(engine) as session:
        session.execute(
            delete(IdempotencyRecord).where(col(IdempotencyRecord.expires_at) < now)
        )
        session.execute(
            delete(AnswerCacheRecord).where(col(AnswerCacheRecord.expires_at) < now)
        )
        session.commit()


def get_session():
    """FastAPI dependency: one database session per request."""
    with Session(engine) as session:
        yield session