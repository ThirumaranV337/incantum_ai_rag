from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import time
from typing import Any

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

from model.eval_models import CategoryMetrics, EvalItemResult, EvalReport, EvalSummary, JudgeVerdict
from rag_components.source_utils import extract_sources_from_documents
from routes.ask_router import DEFAULT_GROQ_BASE_URL, GROQ_MODEL, _build_messages, _format_context

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
DEFAULT_DATASET_PATH = REPO_ROOT / "evaluation" / "rag_eval_dataset.json"
DEFAULT_VECTOR_DB_PATH = BACKEND_DIR / "vector_db" / "incantum_company"
DEFAULT_COLLECTION_NAME = "incantum_company"
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"

REFUSAL_PATTERNS = (
    "do not know",
    "don't know",
    "don't have",
    "do not have",
    "does not include",
    "does not contain",
    "does not mention",
    "not present in the context",
    "not in the context",
    "not in the provided",
    "not mentioned",
    "no information",
    "cannot answer",
    "can't answer",
    "can't determine",
    "cannot determine",
    "unable to answer",
    "not provided in",
    "available company information",
)


def compute_retrieval_metrics(
    expected_pages: list[int],
    retrieved_pages: list[int],
) -> tuple[bool, float, float]:
    """Compute (page_hit, page_recall, reciprocal_rank) for a single answerable query."""
    if not expected_pages:
        return True, 1.0, 1.0

    expected_set = set(expected_pages)
    retrieved_set = set(retrieved_pages)
    hits = expected_set & retrieved_set
    page_hit = len(hits) > 0
    page_recall = len(hits) / len(expected_set)

    reciprocal_rank = 0.0
    for rank, page in enumerate(retrieved_pages, start=1):
        if page in expected_set:
            reciprocal_rank = 1.0 / rank
            break

    return page_hit, page_recall, reciprocal_rank


def detect_refusal(answer: str) -> bool:
    """Heuristically detect whether an answer clearly declines due to missing context."""
    normalized = (answer or "").replace("\u2019", "'").replace("\u2018", "'")
    lowered = " ".join(normalized.lower().split())
    return any(pattern in lowered for pattern in REFUSAL_PATTERNS)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = sum(a * a for a in vec_a) ** 0.5
    norm_b = sum(b * b for b in vec_b) ** 0.5
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def parse_judge_json(raw_text: str) -> JudgeVerdict:
    """Parse JSON from an LLM judge response, stripping optional markdown fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    return JudgeVerdict.model_validate_json(cleaned)


def _mean_or_none(values: list[float | int]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def aggregate_results(
    results: list[EvalItemResult],
    k: int,
    mode: str,
    judge_enabled: bool,
) -> EvalSummary:
    """Aggregate per-item metrics globally and by question category."""
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]

    def _build_cat_metrics(items: list[EvalItemResult]) -> CategoryMetrics:
        ans = [r for r in items if r.answerable]
        unans = [r for r in items if not r.answerable]
        hits = [1.0 if r.page_hit else 0.0 for r in ans if r.page_hit is not None]
        recalls = [r.page_recall for r in ans if r.page_recall is not None]
        rrs = [r.reciprocal_rank for r in ans if r.reciprocal_rank is not None]
        sims = [r.semantic_similarity for r in ans if r.semantic_similarity is not None]
        corr = [r.judge.correctness for r in items if r.judge is not None]
        ground = [r.judge.groundedness for r in items if r.judge is not None]
        rel = [r.judge.relevance for r in items if r.judge is not None]
        ref_checks = [
            1.0
            if (
                r.judge.refused_appropriately
                if (r.judge is not None and r.judge.refused_appropriately is not None)
                else bool(r.refused_detected)
            )
            else 0.0
            for r in unans
            if r.generated_answer is not None
        ]
        return CategoryMetrics(
            count=len(items),
            answerable_count=len(ans),
            page_hit_rate=_mean_or_none(hits),
            mean_page_recall=_mean_or_none(recalls),
            mrr=_mean_or_none(rrs),
            mean_semantic_similarity=_mean_or_none(sims),
            mean_correctness=_mean_or_none(corr),
            mean_groundedness=_mean_or_none(ground),
            mean_relevance=_mean_or_none(rel),
            refusal_accuracy=_mean_or_none(ref_checks),
        )

    grouped: dict[str, list[EvalItemResult]] = defaultdict(list)
    for item in results:
        grouped[item.category].append(item)

    overall = _build_cat_metrics(results)
    ret_latencies = [r.retrieval_latency_ms for r in results]
    gen_latencies = [r.generation_latency_ms for r in results if r.generation_latency_ms is not None]

    return EvalSummary(
        total_questions=len(results),
        answerable_questions=len(answerable),
        unanswerable_questions=len(unanswerable),
        k=k,
        mode=mode,
        judge_enabled=judge_enabled,
        page_hit_rate=overall.page_hit_rate,
        mean_page_recall=overall.mean_page_recall,
        mrr=overall.mrr,
        mean_retrieval_latency_ms=round(sum(ret_latencies) / len(ret_latencies), 2) if ret_latencies else 0.0,
        mean_generation_latency_ms=_mean_or_none(gen_latencies),
        mean_semantic_similarity=overall.mean_semantic_similarity,
        mean_correctness=overall.mean_correctness,
        mean_groundedness=overall.mean_groundedness,
        mean_relevance=overall.mean_relevance,
        refusal_accuracy=overall.refusal_accuracy,
        by_category={cat: _build_cat_metrics(cat_items) for cat, cat_items in sorted(grouped.items())},
    )


def _create_eval_llm(streaming: bool = False) -> ChatOpenAI:
    load_dotenv(BACKEND_DIR / ".env", override=True)
    api_key = os.getenv("GROQ_API", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API is not configured in backend/.env or environment")
    base_url = os.getenv("GROQ_BASE_URL", DEFAULT_GROQ_BASE_URL).strip() or DEFAULT_GROQ_BASE_URL
    return ChatOpenAI(
        model=GROQ_MODEL,
        base_url=base_url,
        api_key=api_key,
        streaming=streaming,
        temperature=0,
    )


def _invoke_with_retry(llm: ChatOpenAI, messages: list[Any], max_attempts: int = 4) -> str:
    """Invoke LLM with simple exponential backoff on transient rate-limit/network errors."""
    delay = 2.0
    for attempt in range(1, max_attempts + 1):
        try:
            response = llm.invoke(messages)
            content = getattr(response, "content", "")
            return content if isinstance(content, str) else str(content)
        except Exception:
            if attempt == max_attempts:
                raise
            time.sleep(delay)
            delay *= 2
    return ""


def judge_answer(
    judge_llm: ChatOpenAI,
    question: str,
    ground_truth: str,
    generated_answer: str,
    documents: list[Any],
    answerable: bool,
) -> JudgeVerdict:
    """Evaluate answer correctness, groundedness, relevance, and refusal with LLM-as-a-judge."""
    context = _format_context(documents)
    system_prompt = (
        "You are a strict RAG evaluator. Return ONLY valid JSON with keys: "
        '"correctness" (int 1-5), "groundedness" (int 1-5), "relevance" (int 1-5), '
        '"refused_appropriately" (bool or null), and "reason" (short string).\n'
        "Scoring rubric:\n"
        "- correctness: 5 if generated answer matches all key facts of ground truth (or properly refuses when unanswerable); 1 if wrong or fabricated.\n"
        "- groundedness: 5 if every factual claim in generated answer is supported by retrieved context (or refuses when missing); 1 if hallucinated.\n"
        "- relevance: 5 if directly and clearly answers the question; 1 if off-topic.\n"
        "- refused_appropriately: true/false if answerable is false, null if answerable is true."
    )
    user_prompt = (
        f"Answerable: {answerable}\n"
        f"Question: {question}\n"
        f"Ground Truth Answer: {ground_truth}\n"
        f"Generated Answer: {generated_answer}\n\n"
        f"Retrieved Context:\n{context}"
    )
    raw = _invoke_with_retry(
        judge_llm,
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
    )
    return parse_judge_json(raw)


def load_eval_items(dataset_path: Path, split: str) -> list[dict[str, Any]]:
    """Load questions from evaluation JSON for 'train', 'test', or 'all'."""
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    if split == "all":
        return list(data.get("train", [])) + list(data.get("test", []))
    if split not in ("train", "test"):
        raise ValueError(f"Unsupported split '{split}'. Use 'train', 'test', or 'all'.")
    return list(data.get(split, []))


def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    split: str = "test",
    k: int = 4,
    mode: str = "retrieval",
    use_judge: bool = False,
    limit: int | None = None,
    delay_seconds: float = 0.3,
    vectorstore: Any | None = None,
    embeddings: Any | None = None,
    answer_llm: ChatOpenAI | None = None,
    judge_llm: ChatOpenAI | None = None,
) -> EvalReport:
    """Execute Stage A retrieval (and optional Stage B generation + judge) evaluation."""
    items = load_eval_items(dataset_path, split)
    if limit is not None:
        items = items[:limit]

    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    if vectorstore is None:
        vectorstore = Chroma(
            collection_name=DEFAULT_COLLECTION_NAME,
            persist_directory=str(DEFAULT_VECTOR_DB_PATH),
            embedding_function=embeddings,
        )

    if mode == "full":
        if answer_llm is None:
            answer_llm = _create_eval_llm(streaming=False)
        if use_judge and judge_llm is None:
            judge_llm = _create_eval_llm(streaming=False)

    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    results: list[EvalItemResult] = []

    for idx, item in enumerate(items, start=1):
        expected_pages = list(item.get("source_pages", []))
        answerable = bool(item.get("answerable", True))

        t0 = time.perf_counter()
        documents = retriever.invoke(item["question"])
        retrieval_ms = (time.perf_counter() - t0) * 1000

        sources = extract_sources_from_documents(documents)
        retrieved_pages = [src.page for src in sources if src.page is not None]

        if answerable:
            page_hit, page_recall, reciprocal_rank = compute_retrieval_metrics(expected_pages, retrieved_pages)
        else:
            page_hit, page_recall, reciprocal_rank = None, None, None

        generated_answer: str | None = None
        generation_ms: float | None = None
        semantic_similarity: float | None = None
        refused_detected: bool | None = None
        judge_verdict: JudgeVerdict | None = None
        item_error: str | None = None

        if mode == "full" and answer_llm is not None:
            try:
                messages = _build_messages(item["question"], documents)
                t_gen = time.perf_counter()
                generated_answer = _invoke_with_retry(answer_llm, messages)
                generation_ms = (time.perf_counter() - t_gen) * 1000
                refused_detected = detect_refusal(generated_answer)

                if answerable:
                    ans_vec = embeddings.embed_query(generated_answer)
                    gt_vec = embeddings.embed_query(item["ground_truth_answer"])
                    semantic_similarity = round(cosine_similarity(ans_vec, gt_vec), 4)

                if use_judge and judge_llm is not None:
                    judge_verdict = judge_answer(
                        judge_llm=judge_llm,
                        question=item["question"],
                        ground_truth=item["ground_truth_answer"],
                        generated_answer=generated_answer,
                        documents=documents,
                        answerable=answerable,
                    )
            except Exception as exc:
                item_error = str(exc)

            if delay_seconds > 0 and idx < len(items):
                time.sleep(delay_seconds)

        results.append(
            EvalItemResult(
                id=item["id"],
                split=item["split"],
                category=item["category"],
                difficulty=item["difficulty"],
                answerable=answerable,
                question=item["question"],
                ground_truth_answer=item["ground_truth_answer"],
                expected_pages=expected_pages,
                retrieved_pages=retrieved_pages,
                page_hit=page_hit,
                page_recall=page_recall,
                reciprocal_rank=reciprocal_rank,
                retrieval_latency_ms=round(retrieval_ms, 2),
                generated_answer=generated_answer,
                generation_latency_ms=round(generation_ms, 2) if generation_ms is not None else None,
                semantic_similarity=semantic_similarity,
                refused_detected=refused_detected,
                judge=judge_verdict,
                error=item_error,
            )
        )

    summary = aggregate_results(results, k=k, mode=mode, judge_enabled=use_judge)
    return EvalReport(
        split=split,
        collection=DEFAULT_COLLECTION_NAME,
        dataset_path=str(dataset_path.relative_to(REPO_ROOT)) if dataset_path.is_relative_to(REPO_ROOT) else dataset_path.name,
        summary=summary,
        results=results,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Incantum AI RAG pipeline.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--split", choices=["train", "test", "all"], default="test")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    parser.add_argument("--judge", action="store_true", help="Enable LLM-as-a-judge scoring in full mode")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--delay", type=float, default=0.3, help="Seconds to wait between LLM calls")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to write JSON evaluation report")
    args = parser.parse_args()

    report = run_evaluation(
        dataset_path=args.dataset,
        split=args.split,
        k=args.k,
        mode=args.mode,
        use_judge=args.judge,
        limit=args.limit,
        delay_seconds=args.delay,
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    print(json.dumps(report.summary.model_dump(), indent=2))


if __name__ == "__main__":
    main()
