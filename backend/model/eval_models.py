from typing import Any

from pydantic import BaseModel, Field


class JudgeVerdict(BaseModel):
    """Structured LLM-as-a-judge evaluation scores for a single RAG answer."""

    correctness: int = Field(ge=1, le=5, description="Factual match against ground truth (1-5)")
    groundedness: int = Field(ge=1, le=5, description="Answer grounded strictly in retrieved context (1-5)")
    relevance: int = Field(ge=1, le=5, description="How directly the answer addresses the question (1-5)")
    refused_appropriately: bool | None = Field(
        default=None,
        description="For unanswerable questions, whether the model clearly refused instead of hallucinating",
    )
    reason: str = Field(default="", description="Brief justification from the judge")


class RetrievalMetricsAtK(BaseModel):
    """Page-level retrieval metrics at cutoff k with first-occurrence duplicate handling."""

    k: int
    page_hit: bool
    recall: float
    precision: float
    ndcg: float
    mrr: float
    unique_pages: int
    duplicate_chunks: int


class EvalItemResult(BaseModel):
    """Per-question evaluation outcome covering retrieval, generation, and judging."""

    id: str
    split: str
    category: str
    difficulty: str
    answerable: bool
    question: str
    ground_truth_answer: str
    expected_pages: list[int] = Field(default_factory=list)
    retrieved_pages: list[int] = Field(default_factory=list)
    page_hit: bool | None = None
    page_recall: float | None = None
    precision: float | None = None
    ndcg: float | None = None
    reciprocal_rank: float | None = None
    metrics_by_k: dict[str, RetrievalMetricsAtK] = Field(default_factory=dict)
    retrieval_latency_ms: float = 0.0
    generated_answer: str | None = None
    generation_latency_ms: float | None = None
    semantic_similarity: float | None = None
    refused_detected: bool | None = None
    judge: JudgeVerdict | None = None
    error: str | None = None


class CategoryMetrics(BaseModel):
    """Aggregated evaluation metrics for a single question category."""

    count: int
    answerable_count: int
    page_hit_rate: float | None = None
    mean_page_recall: float | None = None
    mean_precision: float | None = None
    mean_ndcg: float | None = None
    mrr: float | None = None
    mean_semantic_similarity: float | None = None
    mean_correctness: float | None = None
    mean_groundedness: float | None = None
    mean_relevance: float | None = None
    refusal_accuracy: float | None = None


class EvalSummary(BaseModel):
    """Top-level aggregate metrics for an evaluation run."""

    total_questions: int
    answerable_questions: int
    unanswerable_questions: int
    k: int
    ks: list[int] = Field(default_factory=list)
    mode: str
    judge_enabled: bool
    page_hit_rate: float | None = None
    mean_page_recall: float | None = None
    mean_precision: float | None = None
    mean_ndcg: float | None = None
    mrr: float | None = None
    metrics_by_k: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    mean_retrieval_latency_ms: float = 0.0
    mean_generation_latency_ms: float | None = None
    mean_semantic_similarity: float | None = None
    mean_correctness: float | None = None
    mean_groundedness: float | None = None
    mean_relevance: float | None = None
    refusal_accuracy: float | None = None
    by_category: dict[str, CategoryMetrics] = Field(default_factory=dict)


class EvalReport(BaseModel):
    """Complete evaluation output persisted to JSON."""

    env: str = "dev"
    variant: str | None = None
    retrieval_mode: str = "bi_encoder"
    candidate_k: int | None = None
    reranker_model: str | None = None
    split: str
    collection: str
    vector_db_path: str = ""
    collection_metadata: dict[str, Any] = Field(default_factory=dict)
    dataset_path: str
    summary: EvalSummary
    results: list[EvalItemResult] = Field(default_factory=list)
