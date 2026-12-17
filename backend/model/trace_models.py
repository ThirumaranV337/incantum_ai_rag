from datetime import datetime
import os
from typing import Any

from pydantic import BaseModel
from sqlalchemy import Column, DateTime, JSON
from sqlmodel import Field, SQLModel

from model.idempotency_models import utcnow

DEFAULT_INPUT_COST_PER_1M = 0.15
DEFAULT_OUTPUT_COST_PER_1M = 0.60


def estimate_llm_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
) -> float:
    """Estimate query cost in USD; local CPU embed/rerank models cost $0 externally."""
    if not model or model in ("chroma_dense", "chroma+bm25_rrf") or "MiniLM" in model or "mpnet" in model:
        return 0.0
    in_rate = (
        input_cost_per_1m
        if input_cost_per_1m is not None
        else float(os.getenv("LLM_INPUT_COST_PER_1M", str(DEFAULT_INPUT_COST_PER_1M)))
    )
    out_rate = (
        output_cost_per_1m
        if output_cost_per_1m is not None
        else float(os.getenv("LLM_OUTPUT_COST_PER_1M", str(DEFAULT_OUTPUT_COST_PER_1M)))
    )
    cost = (prompt_tokens / 1_000_000.0) * in_rate + (completion_tokens / 1_000_000.0) * out_rate
    return round(cost, 8)


class TraceSpanRecord(SQLModel, table=True):
    """Per-stage trace span stored in SQLite for live request observability."""

    __tablename__ = "trace_spans"

    id: int | None = Field(default=None, primary_key=True)
    request_id: str = Field(index=True, max_length=64)
    stage: str = Field(index=True, max_length=32)
    model: str = Field(default="", max_length=128)
    duration_ms: float = Field(default=0.0)
    prompt_tokens: int = Field(default=0)
    completion_tokens: int = Field(default=0)
    total_tokens: int = Field(default=0)
    estimated_cost_usd: float = Field(default=0.0)
    outcome: str = Field(default="ok", max_length=16)
    redacted_input: str | None = Field(default=None, max_length=240)
    metadata_json: dict[str, Any] | None = Field(default=None, sa_column=Column(JSON))
    created_at: datetime = Field(
        default_factory=utcnow,
        sa_column=Column(DateTime(timezone=True), nullable=False, index=True),
    )


class TraceSpanOut(BaseModel):
    request_id: str
    stage: str
    model: str
    duration_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    outcome: str
    redacted_input: str | None = None
    created_at: datetime


class StageStats(BaseModel):
    count: int
    p50_ms: float
    p95_ms: float
    total_tokens: int
    total_cost_usd: float


class TraceQueryResponse(BaseModel):
    request_id: str
    filter_request_id: str | None = None
    total_spans: int
    slowest_stage: str | None = None
    stage_summary: dict[str, StageStats]
    spans: list[TraceSpanOut]
