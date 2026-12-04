import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import delete, event
from sqlmodel import Session, SQLModel, create_engine

from model.idempotency_models import IdempotencyRecord, utcnow

load_dotenv()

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


DATABASE_URL = _resolve_sqlite_url(os.getenv("DATABASE_URL", ""))

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)


@event.listens_for(engine, "connect")
def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.close()


def init_db() -> None:
    """Create the table if it doesn't exist."""
    SQLModel.metadata.create_all(engine)


def purge_expired() -> None:
    """Delete expired idempotency rows so the table doesn't grow forever."""
    with Session(engine) as session:
        session.execute(
            delete(IdempotencyRecord).where(IdempotencyRecord.expires_at < utcnow())
        )
        session.commit()


def get_session():
    """FastAPI dependency: one database session per request."""
    with Session(engine) as session:
        yield session