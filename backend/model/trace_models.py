from datetime import datetime
import os
from typing import Any, Literal

from pydantic import BaseModel, Field as PydField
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
    metadata_json: dict[str, Any] | None = None
    created_at: datetime


class FeedbackRecord(SQLModel, table=True):
    """User thumbs-up / thumbs-down feedback linked to a request_id."""

    __tablename__ = "feedback_records"

    id: int | None = Field(default=None, primary_key=True)
    request_id: str = Field(index=True, max_length=64)
    vote: str = Field(max_length=8)
    comment: str | None = Field(default=None, max_length=300)
    created_at: datetime = Field(
        default_factory=utcnow,
        sa_column=Column(DateTime(timezone=True), nullable=False, index=True),
    )


class FeedbackRequest(BaseModel):
    request_id: str = PydField(min_length=1, max_length=64)
    vote: Literal["up", "down"]
    comment: str | None = PydField(default=None, max_length=300)


class FeedbackResponse(BaseModel):
    request_id: str
    vote: Literal["up", "down"]
    sampled: bool = False
    status: str = "recorded"


class AnswerCacheRecord(SQLModel, table=True):
    """TTL answer cache table avoiding duplicate retrieval rerank and LLM calls."""

    __tablename__ = "answer_cache"

    cache_key: str = Field(primary_key=True, max_length=64)
    normalized_question: str = Field(max_length=1000)
    answer: str
    sources_json: list[dict[str, Any]] = Field(sa_column=Column(JSON))
    prompt_tokens: int = Field(default=0)
    completion_tokens: int = Field(default=0)
    hit_count: int = Field(default=0)
    created_at: datetime = Field(
        default_factory=utcnow,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )
    expires_at: datetime = Field(
        sa_column=Column(DateTime(timezone=True), nullable=False, index=True),
    )


class OnlineEvalRecord(SQLModel, table=True):
    """PII-scrubbed sampled trace and feedback record queued for judge scoring."""

    __tablename__ = "online_eval_samples"

    request_id: str = Field(primary_key=True, max_length=64)
    sample_reason: str = Field(default="rate", max_length=32)
    scrubbed_question: str = Field(max_length=1000)
    scrubbed_answer: str = Field(default="")
    feedback_vote: str | None = Field(default=None, max_length=8)
    judge_model: str | None = Field(default=None, max_length=128)
    judge_correctness: int | None = Field(default=None)
    judge_groundedness: int | None = Field(default=None)
    judge_relevance: int | None = Field(default=None)
    judge_reason: str | None = Field(default=None)
    created_at: datetime = Field(
        default_factory=utcnow,
        sa_column=Column(DateTime(timezone=True), nullable=False, index=True),
    )


class OnlineEvalOut(BaseModel):
    request_id: str
    sample_reason: str
    scrubbed_question: str
    feedback_vote: str | None = None
    judge_model: str | None = None
    judge_correctness: int | None = None
    judge_groundedness: int | None = None
    judge_relevance: int | None = None
    judge_reason: str | None = None
    created_at: datetime


class AlertItem(BaseModel):
    rule: str
    severity: Literal["warning", "critical"]
    message: str
    value: float
    threshold: float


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
    end_to_end_p95_ms: float = 0.0
    total_requests: int = 0
    error_count: int = 0
    error_rate: float = 0.0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    avg_cost_per_query_usd: float = 0.0
    cache_hits: int = 0
    cache_hit_rate: float = 0.0
    retrieval_score_spread: dict[str, float] = PydField(default_factory=dict)
    feedback_counts: dict[str, int | float] = PydField(default_factory=dict)
    alerts: list[AlertItem] = PydField(default_factory=list)
    sampled_evals: list[OnlineEvalOut] = PydField(default_factory=list)
    stage_summary: dict[str, StageStats]
    spans: list[TraceSpanOut]
