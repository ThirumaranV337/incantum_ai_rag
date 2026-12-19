from typing import Any, Literal

from pydantic import BaseModel, Field


class EvalDatasetRecord(BaseModel):
    """Fixed schema for each line in evaluation/rag_eval_v2.jsonl and evaluation/rag_eval_v3.jsonl."""

    version: str = Field(default="2.0", description="Dataset schema/release version tag")
    id: str = Field(description="Unique question identifier")
    split: Literal["dev", "val_v2", "sealed_test", "sealed_test_v3", "adversarial"] = Field(description="Dataset split")
    question: str = Field(min_length=1, description="Humanized evaluation query")
    ground_truth_answer: str = Field(min_length=1, description="Reference answer grounded in source corpus")
    category: Literal["single_fact", "single_doc_reasoning", "multi_doc_synthesis", "unanswerable", "adversarial"]
    difficulty: Literal["easy", "medium", "hard"]
    source_doc_ids: list[str] = Field(default_factory=list)
    source_pages: list[int] = Field(default_factory=list)
    source_file: str = Field(default="Incantum_AI_Synthetic_RAG_Dataset.pdf")
    answerable: bool = Field(description="Whether the corpus supports answering the question")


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
    """Per-question evaluation outcome covering retrieval, generation, tokens, and judging."""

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
    embed_latency_ms: float = 0.0
    retrieve_latency_ms: float = 0.0
    rerank_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    generated_answer: str | None = None
    generation_latency_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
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
    metrics_by_k: dict[str, dict[str, float | None]] = Field(default_factory=dict)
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
    p95_retrieval_latency_ms: float = 0.0
    mean_generation_latency_ms: float | None = None
    p95_generation_latency_ms: float | None = None
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    cost_per_query_usd: float = 0.0
    cost_per_1000_queries_usd: float = 0.0
    slowest_stage: str | None = None
    stage_latencies_ms: dict[str, dict[str, float]] = Field(default_factory=dict)
    mean_semantic_similarity: float | None = None
    mean_correctness: float | None = None
    mean_groundedness: float | None = None
    mean_relevance: float | None = None
    refusal_accuracy: float | None = None
    by_category: dict[str, CategoryMetrics] = Field(default_factory=dict)


class EvalReport(BaseModel):
    """Complete evaluation output persisted to JSON."""

    git_commit: str = "unknown"
    config_hash: str = ""
    dataset_version: str = "1.0"
    env: str = "dev"
    variant: str | None = None
    retrieval_mode: str = "dense"
    candidate_k: int | None = None
    reranker_model: str | None = None
    judge_model: str | None = None
    split: str
    collection: str
    vector_db_path: str = ""
    collection_metadata: dict[str, Any] = Field(default_factory=dict)
    dataset_path: str
    summary: EvalSummary
    results: list[EvalItemResult] = Field(default_factory=list)
