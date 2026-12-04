import os

from dotenv import load_dotenv
from sqlalchemy import delete
from sqlmodel import Session, SQLModel, create_engine

from model.idempotency_models import IdempotencyRecord, utcnow

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is not set in .env")

engine = create_engine(DATABASE_URL, pool_pre_ping=True)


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