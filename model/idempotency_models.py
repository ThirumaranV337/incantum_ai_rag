from datetime import datetime, timezone##used to store the time in the data base 

from sqlalchemy import Column, DateTime##used to add our own customized columns 
from sqlalchemy.dialects.postgresql import JSONB##used to store the data in json formatONB
from sqlmodel import Field, SQLModel##used to create the database schemaodel


def utcnow() -> datetime:##recently the sqlmodel depricated the dump time so we using this to convert to the regional time 
    return datetime.now(timezone.utc)


class IdempotencyRecord(SQLModel, table=True):
    __tablename__ = "idempotency_records"##this is the name of the table in the databasey_records

    key: str = Field(primary_key=True, max_length=255)
    request_hash: str = Field(max_length=64)
    status: str = Field(default="in_progress")  # "in_progress" or "completed"
    response_body: dict | None = Field(default=None, sa_column=Column(JSONB))
    created_at: datetime = Field(
        default_factory=utcnow,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )
    expires_at: datetime = Field(
        sa_column=Column(DateTime(timezone=True), nullable=False, index=True)
    )