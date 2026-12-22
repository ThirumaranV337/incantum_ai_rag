from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

from config import AppEnv, ChunkerVariant, get_settings
from evaluation.refusal_patterns import REFUSAL_PATTERNS
from model.eval_models import (
    CategoryMetrics,
    EvalDatasetRecord,
    EvalItemResult,
    EvalReport,
    EvalSummary,
    JudgeVerdict,
    RetrievalMetricsAtK,
)
from model.trace_models import estimate_llm_cost_usd
from rag_components.data_ingestion import DocumentIngestion
from rag_components.hybrid_reranker import HybridReranker
from rag_components.source_utils import extract_sources_from_documents
from routes.ask_router import (
    DEFAULT_GROQ_BASE_URL,
    GROQ_MODEL,
    _build_messages,
    _format_context,
    build_openrouter_extra_body,
    pack_documents_by_budget,
)

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
DEFAULT_DATASET_PATH = REPO_ROOT / "evaluation" / "rag_eval_v2.jsonl"
ALL_VARIANTS: tuple[ChunkerVariant, ...] = ("recursive_only", "header_only", "combined")
ALL_RETRIEVAL_MODES = ("dense", "hybrid", "dense_rerank", "hybrid_rerank")
DEFAULT_JUDGE_MODEL = "qwen/qwen3.8-27b"


def compute_retrieval_metrics(
    expected_pages: list[int],
    retrieved_pages: list[int],
    k: int | None = None,
) -> RetrievalMetricsAtK:
    """
    Compute page-level Hit@k, Recall@k, Precision@k, nDCG@k, and MRR@k.

    Duplicate-page rule for Precision@k and nDCG@k:
      An expected page is credited at most once on its first-ranked occurrence in
      retrieved_pages[:k]. Duplicate chunks from an already-credited page get
      rel=0 so repeated chunks from one page cannot inflate Precision@k or nDCG@k.
    """
    cutoff = len(retrieved_pages) if k is None else max(k, 1)
    top_k = retrieved_pages[:cutoff]
    unique_pages = len(set(top_k))
    duplicate_chunks = len(top_k) - unique_pages

    if not expected_pages:
        return RetrievalMetricsAtK(
            k=cutoff,
            page_hit=True,
            recall=1.0,
            precision=1.0,
            ndcg=1.0,
            mrr=1.0,
            unique_pages=unique_pages,
            duplicate_chunks=duplicate_chunks,
        )

    expected_set = set(expected_pages)
    seen_relevant: set[int] = set()
    dcg = 0.0
    mrr = 0.0

    for rank, page in enumerate(top_k, start=1):
        if page in expected_set and page not in seen_relevant:
            seen_relevant.add(page)
            dcg += 1.0 / math.log2(rank + 1)
            if mrr == 0.0:
                mrr = 1.0 / rank

    ideal_hits = min(len(expected_set), cutoff)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))

    return RetrievalMetricsAtK(
        k=cutoff,
        page_hit=len(seen_relevant) > 0,
        recall=len(seen_relevant) / len(expected_set),
        precision=len(seen_relevant) / cutoff,
        ndcg=(dcg / idcg) if idcg > 0 else 0.0,
        mrr=mrr,
        unique_pages=unique_pages,
        duplicate_chunks=duplicate_chunks,
    )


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
    return 0.0 if (norm_a == 0.0 or norm_b == 0.0) else dot / (norm_a * norm_b)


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


def _mean(values: list[float | int]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return round(ordered[idx], 2)


def aggregate_results(
    results: list[EvalItemResult],
    ks: list[int],
    primary_k: int,
    mode: str,
    judge_enabled: bool,
) -> EvalSummary:
    """Aggregate per-item metrics globally, across k cutoffs, and by category."""
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]

    def build_cat(items: list[EvalItemResult]) -> CategoryMetrics:
        ans = [r for r in items if r.answerable]
        unans = [r for r in items if not r.answerable]
        cat_by_k: dict[str, dict[str, float | None]] = {}
        for cutoff in ks:
            key = str(cutoff)
            per_k = [r.metrics_by_k[key] for r in ans if key in r.metrics_by_k]
            cat_by_k[key] = {
                "hit_rate": _mean([1.0 if m.page_hit else 0.0 for m in per_k]),
                "recall": _mean([m.recall for m in per_k]),
                "precision": _mean([m.precision for m in per_k]),
                "ndcg": _mean([m.ndcg for m in per_k]),
                "mrr": _mean([m.mrr for m in per_k]),
            }

        return CategoryMetrics(
            count=len(items),
            answerable_count=len(ans),
            page_hit_rate=_mean([1.0 if r.page_hit else 0.0 for r in ans if r.page_hit is not None]),
            mean_page_recall=_mean([r.page_recall for r in ans if r.page_recall is not None]),
            mean_precision=_mean([r.precision for r in ans if r.precision is not None]),
            mean_ndcg=_mean([r.ndcg for r in ans if r.ndcg is not None]),
            mrr=_mean([r.reciprocal_rank for r in ans if r.reciprocal_rank is not None]),
            metrics_by_k=cat_by_k,
            mean_semantic_similarity=_mean([r.semantic_similarity for r in ans if r.semantic_similarity is not None]),
            mean_correctness=_mean([r.judge.correctness for r in items if r.judge is not None]),
            mean_groundedness=_mean([r.judge.groundedness for r in items if r.judge is not None]),
            mean_relevance=_mean([r.judge.relevance for r in items if r.judge is not None]),
            refusal_accuracy=_mean([
                1.0
                if (
                    r.judge.refused_appropriately
                    if (r.judge is not None and r.judge.refused_appropriately is not None)
                    else bool(r.refused_detected)
                )
                else 0.0
                for r in unans
                if r.generated_answer is not None
            ]),
        )

    grouped: dict[str, list[EvalItemResult]] = defaultdict(list)
    for item in results:
        grouped[item.category].append(item)

    overall = build_cat(results)
    ret_latencies = [r.retrieval_latency_ms for r in results]
    gen_latencies = [r.generation_latency_ms for r in results if r.generation_latency_ms is not None]
    stage_series: dict[str, list[float]] = {
        "embed": [r.embed_latency_ms for r in results if r.embed_latency_ms > 0],
        "retrieve": [r.retrieve_latency_ms for r in results if r.retrieve_latency_ms > 0],
        "rerank": [r.rerank_latency_ms for r in results if r.rerank_latency_ms > 0],
        "generate": gen_latencies,
    }
    stage_latencies_ms = {
        name: {"p50": _percentile(vals, 0.50) or 0.0, "p95": _percentile(vals, 0.95) or 0.0}
        for name, vals in stage_series.items()
        if vals
    }
    slowest_stage = (
        max(stage_latencies_ms.items(), key=lambda kv: kv[1]["p95"])[0]
        if stage_latencies_ms
        else None
    )
    total_cost = sum(r.estimated_cost_usd for r in results)
    cost_per_query = round(total_cost / len(results), 8) if results else 0.0

    return EvalSummary(
        total_questions=len(results),
        answerable_questions=len(answerable),
        unanswerable_questions=len(unanswerable),
        k=primary_k,
        ks=ks,
        mode=mode,
        judge_enabled=judge_enabled,
        page_hit_rate=overall.page_hit_rate,
        mean_page_recall=overall.mean_page_recall,
        mean_precision=overall.mean_precision,
        mean_ndcg=overall.mean_ndcg,
        mrr=overall.mrr,
        metrics_by_k=overall.metrics_by_k,
        mean_retrieval_latency_ms=round(sum(ret_latencies) / len(ret_latencies), 2) if ret_latencies else 0.0,
        p95_retrieval_latency_ms=_percentile(ret_latencies, 0.95) or 0.0,
        mean_generation_latency_ms=_mean(gen_latencies),
        p95_generation_latency_ms=_percentile(gen_latencies, 0.95),
        total_prompt_tokens=sum(r.prompt_tokens for r in results),
        total_completion_tokens=sum(r.completion_tokens for r in results),
        total_tokens=sum(r.total_tokens for r in results),
        cost_per_query_usd=cost_per_query,
        cost_per_1000_queries_usd=round(cost_per_query * 1000.0, 4),
        slowest_stage=slowest_stage,
        stage_latencies_ms=stage_latencies_ms,
        mean_semantic_similarity=overall.mean_semantic_similarity,
        mean_correctness=overall.mean_correctness,
        mean_groundedness=overall.mean_groundedness,
        mean_relevance=overall.mean_relevance,
        refusal_accuracy=overall.refusal_accuracy,
        by_category={cat: build_cat(cat_items) for cat, cat_items in sorted(grouped.items())},
    )


def _create_eval_llm(model_name: str = GROQ_MODEL) -> ChatOpenAI:
    load_dotenv(BACKEND_DIR / ".env", override=True)
    api_key = os.getenv("GROQ_API", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API is not configured in backend/.env or environment")
    base_url = os.getenv("GROQ_BASE_URL", DEFAULT_GROQ_BASE_URL).strip() or DEFAULT_GROQ_BASE_URL
    extra_body = build_openrouter_extra_body(
        base_url,
        require_parameters=True,
        reasoning_effort="low" if model_name == DEFAULT_JUDGE_MODEL else None,
    )
    kwargs: dict[str, Any] = {
        "model": model_name,
        "base_url": base_url,
        "api_key": api_key,
        "streaming": False,
        "temperature": 0,
    }
    if extra_body is not None:
        kwargs["extra_body"] = extra_body
        kwargs["max_tokens"] = 2500
    return ChatOpenAI(**kwargs)


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _invoke_with_retry(llm: ChatOpenAI, messages: list[Any], max_attempts: int = 4) -> tuple[str, int, int, int]:
    delay = 2.0
    for attempt in range(1, max_attempts + 1):
        try:
            response = llm.invoke(messages)
            content = getattr(response, "content", "")
            text = content if isinstance(content, str) else str(content)
            usage = getattr(response, "usage_metadata", None) or {}
            if not usage:
                usage = (getattr(response, "response_metadata", None) or {}).get("token_usage") or {}
            in_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
            tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
            return text, in_tok, out_tok, tot_tok
        except Exception:
            if attempt == max_attempts:
                raise
            time.sleep(delay)
            delay *= 2
    return "", 0, 0, 0


def _load_dataset_items(dataset_path: Path, split: str) -> list[dict[str, Any]]:
    """Load items from either v2 .jsonl (validated) or legacy .json split files."""
    if dataset_path.suffix.lower() == ".jsonl":
        records = [
            EvalDatasetRecord.model_validate_json(line).model_dump()
            for line in dataset_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if split == "all":
            return records
        return [r for r in records if r["split"] == split]

    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    if split == "all":
        return list(data.get("train", [])) + list(data.get("test", []))
    return list(data.get(split, []))


def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    split: str = "dev",
    k: int | None = None,
    ks: list[int] | None = None,
    mode: str = "retrieval",
    use_judge: bool = False,
    limit: int | None = None,
    delay_seconds: float = 0.3,
    env: AppEnv = "dev",
    variant: ChunkerVariant | None = None,
    vector_db_path: Path | None = None,
    collection_name: str | None = None,
    rebuild: bool = False,
    retrieval_mode: str = "dense",
    candidate_k: int = 30,
    reranker_model: str | None = None,
    judge_model: str | None = None,
    context_token_budget: int = 0,
    vectorstore: Any | None = None,
    embeddings: Any | None = None,
    reranker: HybridReranker | None = None,
    answer_llm: ChatOpenAI | None = None,
    judge_llm: ChatOpenAI | None = None,
) -> EvalReport:
    """Execute Stage A retrieval (at multiple k cutoffs) and optional Stage B generation/judge."""
    items = _load_dataset_items(dataset_path, split)
    if limit is not None:
        items = items[:limit]

    resolved_ks = sorted(set(ks or ([k] if k is not None else [5, 10])))
    primary_k = k if k is not None else resolved_ks[0]
    max_k = max(resolved_ks)
    norm_mode = "dense" if retrieval_mode == "bi_encoder" else retrieval_mode

    settings = get_settings(
        env=env,
        chunker_variant=variant,
        vector_db_path=vector_db_path,
        collection_name=collection_name,
    )
    resolved_reranker_model = reranker_model or settings.reranker_model
    resolved_judge_model = (
        judge_model
        or os.getenv("EVAL_JUDGE_MODEL", "").strip()
        or DEFAULT_JUDGE_MODEL
    )
    dataset_version = str(items[0].get("version", "1.0")) if items else "1.0"
    config_payload = json.dumps(
        {
            "env": settings.env,
            "variant": settings.chunker_variant,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "embedding_model": settings.embedding_model,
            "retrieval_mode": norm_mode,
            "candidate_k": candidate_k,
            "reranker_model": resolved_reranker_model,
            "ks": resolved_ks,
            "mode": mode,
            "use_judge": use_judge,
            "judge_model": resolved_judge_model if use_judge else None,
            "context_token_budget": context_token_budget,
        },
        sort_keys=True,
    )
    config_hash = sha256(config_payload.encode("utf-8")).hexdigest()[:12]

    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    if vectorstore is None:
        if variant is not None or rebuild:
            ingestion = DocumentIngestion(
                embedding_model=settings.embedding_model,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                device="cpu",
                chunker_variant=settings.chunker_variant,
                embeddings=embeddings,
            )
            vectorstore = ingestion.load_or_create_vector_database(
                path_name=str(settings.pdf_dir),
                vector_name=str(settings.vector_db_path),
                collection_name=settings.collection_name,
                rebuild_on_mismatch=(rebuild and settings.env == "dev"),
            )
        else:
            vectorstore = Chroma(
                collection_name=settings.collection_name,
                persist_directory=str(settings.vector_db_path),
                embedding_function=embeddings,
            )

    if mode == "full":
        if answer_llm is None:
            answer_llm = _create_eval_llm(GROQ_MODEL)
        if use_judge and judge_llm is None:
            judge_llm = _create_eval_llm(resolved_judge_model)

    if norm_mode in ("hybrid", "dense_rerank", "hybrid_rerank") and reranker is None:
        reranker = HybridReranker(
            vectorstore=vectorstore,
            reranker_model=resolved_reranker_model if norm_mode in ("dense_rerank", "hybrid_rerank") else None,
        )
    retriever = None if reranker is not None else vectorstore.as_retriever(search_kwargs={"k": max_k})
    results: list[EvalItemResult] = []

    for idx, item in enumerate(items, start=1):
        expected_pages = list(item.get("source_pages", []))
        answerable = bool(item.get("answerable", True))

        t0 = time.perf_counter()
        embed_ms = 0.0
        retrieve_ms = 0.0
        rerank_ms = 0.0
        if isinstance(reranker, HybridReranker):
            documents, timings = reranker.retrieve_with_timings(
                item["question"],
                retrieval_mode=norm_mode,
                candidate_k=candidate_k,
                top_k=max_k,
            )
            embed_ms = timings["embed_ms"]
            retrieve_ms = timings["retrieve_ms"]
            rerank_ms = timings["rerank_ms"]
        elif norm_mode == "hybrid_rerank" and reranker is not None:
            documents = reranker.retrieve_and_rerank(item["question"], candidate_k=candidate_k, top_k=max_k)
        elif norm_mode == "dense_rerank" and reranker is not None:
            documents = reranker.retrieve_dense_and_rerank(item["question"], candidate_k=candidate_k, top_k=max_k)
        elif norm_mode == "hybrid" and reranker is not None:
            documents = reranker.retrieve_hybrid(item["question"], candidate_k=max(candidate_k, max_k))[:max_k]
        elif isinstance(vectorstore, Chroma) and hasattr(embeddings, "embed_query"):
            t_emb = time.perf_counter()
            q_vec = embeddings.embed_query(item["question"])
            embed_ms = round((time.perf_counter() - t_emb) * 1000, 2)
            t_ret = time.perf_counter()
            documents = vectorstore.similarity_search_by_vector(q_vec, k=max_k)
            retrieve_ms = round((time.perf_counter() - t_ret) * 1000, 2)
        elif retriever is not None:
            documents = retriever.invoke(item["question"])
            retrieve_ms = round((time.perf_counter() - t0) * 1000, 2)
        else:
            documents = []
        retrieval_ms = (time.perf_counter() - t0) * 1000

        sources = extract_sources_from_documents(documents)
        retrieved_pages = [src.page for src in sources if src.page is not None]

        metrics_by_k: dict[str, RetrievalMetricsAtK] = {}
        primary_metrics: RetrievalMetricsAtK | None = None
        if answerable:
            for cutoff in resolved_ks:
                metrics_by_k[str(cutoff)] = compute_retrieval_metrics(expected_pages, retrieved_pages, k=cutoff)
            primary_metrics = metrics_by_k.get(str(primary_k)) or compute_retrieval_metrics(
                expected_pages, retrieved_pages, k=primary_k
            )

        generated_answer: str | None = None
        generation_ms: float | None = None
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        semantic_similarity: float | None = None
        refused_detected: bool | None = None
        judge_verdict: JudgeVerdict | None = None
        item_error: str | None = None

        if mode == "full" and answer_llm is not None:
            try:
                gen_docs = pack_documents_by_budget(documents[:primary_k], context_token_budget)
                messages = _build_messages(item["question"], gen_docs)
                t_gen = time.perf_counter()
                generated_answer, prompt_tokens, completion_tokens, total_tokens = _invoke_with_retry(answer_llm, messages)
                generation_ms = (time.perf_counter() - t_gen) * 1000
                refused_detected = detect_refusal(generated_answer)

                if answerable:
                    ans_vec = embeddings.embed_query(generated_answer)
                    gt_vec = embeddings.embed_query(item["ground_truth_answer"])
                    semantic_similarity = round(cosine_similarity(ans_vec, gt_vec), 4)

                if use_judge and judge_llm is not None:
                    judge_system = (
                        "You are a strict RAG evaluator. Return ONLY valid JSON with keys: "
                        '"correctness" (int 1-5), "groundedness" (int 1-5), "relevance" (int 1-5), '
                        '"refused_appropriately" (bool or null), and "reason" (short string).'
                    )
                    judge_user = (
                        f"Answerable: {answerable}\nQuestion: {item['question']}\n"
                        f"Ground Truth Answer: {item['ground_truth_answer']}\n"
                        f"Generated Answer: {generated_answer}\n\n"
                        f"Retrieved Context:\n{_format_context(gen_docs)}"
                    )
                    raw_judge, _ji, _jo, _jt = _invoke_with_retry(
                        judge_llm,
                        [SystemMessage(content=judge_system), HumanMessage(content=judge_user)],
                    )
                    judge_verdict = parse_judge_json(raw_judge)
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
                page_hit=primary_metrics.page_hit if primary_metrics else None,
                page_recall=primary_metrics.recall if primary_metrics else None,
                precision=primary_metrics.precision if primary_metrics else None,
                ndcg=primary_metrics.ndcg if primary_metrics else None,
                reciprocal_rank=primary_metrics.mrr if primary_metrics else None,
                metrics_by_k=metrics_by_k,
                embed_latency_ms=embed_ms,
                retrieve_latency_ms=retrieve_ms,
                rerank_latency_ms=rerank_ms,
                retrieval_latency_ms=round(retrieval_ms, 2),
                generated_answer=generated_answer,
                generation_latency_ms=round(generation_ms, 2) if generation_ms is not None else None,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                estimated_cost_usd=estimate_llm_cost_usd(GROQ_MODEL, prompt_tokens, completion_tokens) if total_tokens else 0.0,
                semantic_similarity=semantic_similarity,
                refused_detected=refused_detected,
                judge=judge_verdict,
                error=item_error,
            )
        )

    collection_meta = dict(getattr(getattr(vectorstore, "_collection", None), "metadata", None) or {})
    rel_db_path = (
        str(settings.vector_db_path.relative_to(REPO_ROOT))
        if settings.vector_db_path.is_relative_to(REPO_ROOT)
        else str(settings.vector_db_path)
    )
    return EvalReport(
        git_commit=_get_git_commit(),
        config_hash=config_hash,
        dataset_version=dataset_version,
        env=settings.env,
        variant=variant or (collection_meta.get("chunker_variant") if collection_meta else None),
        retrieval_mode=norm_mode,
        candidate_k=candidate_k if norm_mode in ("hybrid", "dense_rerank", "hybrid_rerank") else None,
        reranker_model=resolved_reranker_model if norm_mode in ("dense_rerank", "hybrid_rerank") else None,
        judge_model=resolved_judge_model if (mode == "full" and use_judge) else None,
        split=split,
        collection=settings.collection_name,
        vector_db_path=rel_db_path,
        collection_metadata=collection_meta,
        dataset_path=(
            str(dataset_path.relative_to(REPO_ROOT)) if dataset_path.is_relative_to(REPO_ROOT) else dataset_path.name
        ),
        summary=aggregate_results(results, ks=resolved_ks, primary_k=primary_k, mode=mode, judge_enabled=use_judge),
        results=results,
    )


def check_thresholds_and_write_summary(
    report: EvalReport,
    min_hit_rate: float | None = None,
    min_recall_at_5: float | None = None,
    summary_file: Path | None = None,
) -> list[str]:
    """Validate loose retrieval thresholds and optionally append a Markdown summary."""
    m5 = report.summary.metrics_by_k.get("5") or {}
    m10 = report.summary.metrics_by_k.get("10") or {}
    hit_rate_5 = m5.get("hit_rate", report.summary.page_hit_rate)
    recall_5 = m5.get("recall", report.summary.mean_page_recall)

    failures: list[str] = []
    if min_hit_rate is not None and (hit_rate_5 is None or hit_rate_5 < min_hit_rate):
        failures.append(f"hit_rate@5={hit_rate_5} < min_hit_rate={min_hit_rate}")
    if min_recall_at_5 is not None and (recall_5 is None or recall_5 < min_recall_at_5):
        failures.append(f"recall@5={recall_5} < min_recall_at_5={min_recall_at_5}")

    if summary_file is not None:
        status = "FAILED" if failures else "PASSED"
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"### RAG Retrieval CI Gate — {status}",
            "",
            f"- **Mode / Variant:** `{report.retrieval_mode}` / `{report.variant}` (`split={report.split}`, `{report.summary.answerable_questions}/{report.summary.total_questions}` answerable)",
            "",
            "| Metric | Value | Threshold |",
            "| --- | ---: | ---: |",
            f"| Hit Rate@5 | {hit_rate_5 if hit_rate_5 is not None else 'n/a'} | {min_hit_rate if min_hit_rate is not None else '-'} |",
            f"| Recall@5 | {recall_5 if recall_5 is not None else 'n/a'} | {min_recall_at_5 if min_recall_at_5 is not None else '-'} |",
            f"| Precision@5 | {m5.get('precision', 'n/a')} | - |",
            f"| nDCG@5 | {m5.get('ndcg', 'n/a')} | - |",
            f"| MRR@5 | {m5.get('mrr', 'n/a')} | - |",
            f"| Recall@10 | {m10.get('recall', 'n/a')} | - |",
            f"| Mean Retrieval Latency | {report.summary.mean_retrieval_latency_ms} ms | - |",
            f"| P95 Retrieval Latency | {report.summary.p95_retrieval_latency_ms} ms | - |",
            "",
        ]
        if failures:
            lines.append("**Threshold failures:** " + "; ".join(failures))
            lines.append("")
        with summary_file.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines))

    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Incantum AI RAG pipeline.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--split", type=str, default="dev", help="Dataset split (e.g. dev, sealed_test, sealed_test_v3, all)")
    parser.add_argument("--env", choices=["dev", "prod"], default="dev")
    parser.add_argument("--variant", choices=list(ALL_VARIANTS), default="combined")
    parser.add_argument("--vector-db-path", type=Path, default=None)
    parser.add_argument("--collection-name", type=str, default=None)
    parser.add_argument(
        "--retrieval-mode",
        choices=["dense", "bi_encoder", "hybrid", "dense_rerank", "hybrid_rerank"],
        default="dense",
    )
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--reranker-model", type=str, default=None)
    parser.add_argument("--judge-model", type=str, default=None, help=f"Separate judge model (default: {DEFAULT_JUDGE_MODEL})")
    parser.add_argument("--context-token-budget", type=int, default=0, help="Context token budget limit (0 = unlimited)")
    parser.add_argument("--k", type=int, default=None, help="Primary k cutoff (defaults to first value in --ks)")
    parser.add_argument("--ks", type=int, nargs="+", default=[5, 10], help="Cutoffs to report (e.g. --ks 5 10)")
    parser.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--compare-variants", action="store_true")
    parser.add_argument("--compare-retrieval-modes", action="store_true", help="Compare dense, hybrid, dense_rerank, hybrid_rerank")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--delay", type=float, default=0.3)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--min-hit-rate", type=float, default=None, help="Fail if Hit Rate@5 falls below this value")
    parser.add_argument("--min-recall-at-5", type=float, default=None, help="Fail if Recall@5 falls below this value")
    parser.add_argument("--summary-file", type=Path, default=None, help="Optional Markdown file (e.g. $GITHUB_STEP_SUMMARY)")
    args = parser.parse_args()

    if args.compare_retrieval_modes:
        settings = get_settings(env=args.env, chunker_variant=args.variant)
        shared_embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        vs = Chroma(
            collection_name=settings.collection_name,
            persist_directory=str(settings.vector_db_path),
            embedding_function=shared_embeddings,
        )
        shared_reranker = HybridReranker(
            vectorstore=vs,
            reranker_model=args.reranker_model or settings.reranker_model,
        )
        rows = []
        for rmode in ALL_RETRIEVAL_MODES:
            rep = run_evaluation(
                dataset_path=args.dataset,
                split=args.split,
                k=args.k,
                ks=args.ks,
                mode=args.mode,
                use_judge=args.judge,
                limit=args.limit,
                delay_seconds=args.delay,
                env=args.env,
                variant=args.variant,
                retrieval_mode=rmode,
                candidate_k=args.candidate_k,
                reranker_model=args.reranker_model,
                judge_model=args.judge_model,
                vectorstore=vs,
                embeddings=shared_embeddings,
                reranker=None if rmode == "dense" else shared_reranker,
            )
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                per_path = args.output.parent / f"{args.output.stem}_{rmode}{args.output.suffix}"
                per_path.write_text(rep.model_dump_json(indent=2), encoding="utf-8")
            rows.append({
                "retrieval_mode": rmode,
                "mean_latency_ms": rep.summary.mean_retrieval_latency_ms,
                "p95_latency_ms": rep.summary.p95_retrieval_latency_ms,
                "metrics_by_k": rep.summary.metrics_by_k,
                "by_category": {
                    cat: {"count": cm.count, "metrics_by_k": cm.metrics_by_k}
                    for cat, cm in rep.summary.by_category.items()
                },
            })
        payload = {
            "git_commit": _get_git_commit(),
            "config_hash": sha256(
                json.dumps({"split": args.split, "env": args.env, "variant": args.variant, "ks": args.ks, "candidate_k": args.candidate_k}, sort_keys=True).encode("utf-8")
            ).hexdigest()[:12],
            "dataset_version": str(_load_dataset_items(args.dataset, args.split)[0].get("version", "1.0")) if _load_dataset_items(args.dataset, args.split) else "1.0",
            "split": args.split,
            "env": args.env,
            "variant": args.variant,
            "modes": rows,
        }
        if args.output is not None:
            args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return

    if args.compare_variants:
        shared_embeddings = HuggingFaceEmbeddings(
            model_name=get_settings(env="dev").embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        comparison: list[dict[str, Any]] = []
        for variant_name in ALL_VARIANTS:
            report = run_evaluation(
                dataset_path=args.dataset,
                split=args.split,
                k=args.k,
                ks=args.ks,
                mode=args.mode,
                use_judge=args.judge,
                limit=args.limit,
                delay_seconds=args.delay,
                env="dev",
                variant=variant_name,
                rebuild=args.rebuild,
                retrieval_mode=args.retrieval_mode,
                candidate_k=args.candidate_k,
                reranker_model=args.reranker_model,
                embeddings=shared_embeddings,
            )
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                per_path = args.output.parent / f"{args.output.stem}_{variant_name}{args.output.suffix}"
                per_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

            m5 = report.summary.metrics_by_k.get("5", {})
            m10 = report.summary.metrics_by_k.get("10", {})
            comparison.append({
                "variant": variant_name,
                "collection": report.collection,
                "chunk_count_meta": report.collection_metadata,
                "recall@5": m5.get("recall"),
                "precision@5": m5.get("precision"),
                "ndcg@5": m5.get("ndcg"),
                "mrr@5": m5.get("mrr"),
                "recall@10": m10.get("recall"),
                "precision@10": m10.get("precision"),
                "ndcg@10": m10.get("ndcg"),
                "latency_ms": report.summary.mean_retrieval_latency_ms,
                "p95_latency_ms": report.summary.p95_retrieval_latency_ms,
            })

        ranked = sorted(
            comparison,
            key=lambda row: (
                row.get("recall@5") or 0.0,
                row.get("ndcg@5") or 0.0,
                row.get("recall@10") or 0.0,
                row.get("precision@5") or 0.0,
            ),
            reverse=True,
        )
        payload = {
            "git_commit": _get_git_commit(),
            "config_hash": sha256(
                json.dumps({"split": args.split, "env": "dev", "ks": args.ks, "retrieval_mode": args.retrieval_mode, "candidate_k": args.candidate_k}, sort_keys=True).encode("utf-8")
            ).hexdigest()[:12],
            "dataset_version": str(_load_dataset_items(args.dataset, args.split)[0].get("version", "1.0")) if _load_dataset_items(args.dataset, args.split) else "1.0",
            "split": args.split,
            "winner": ranked[0]["variant"],
            "variants": ranked,
        }
        if args.output is not None:
            args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return

    report = run_evaluation(
        dataset_path=args.dataset,
        split=args.split,
        k=args.k,
        ks=args.ks,
        mode=args.mode,
        use_judge=args.judge,
        limit=args.limit,
        delay_seconds=args.delay,
        env=args.env,
        variant=args.variant,
        vector_db_path=args.vector_db_path,
        collection_name=args.collection_name,
        rebuild=args.rebuild,
        retrieval_mode=args.retrieval_mode,
        candidate_k=args.candidate_k,
        reranker_model=args.reranker_model,
        judge_model=args.judge_model,
        context_token_budget=args.context_token_budget,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(json.dumps(report.summary.model_dump(), indent=2))

    failures = check_thresholds_and_write_summary(
        report,
        min_hit_rate=args.min_hit_rate,
        min_recall_at_5=args.min_recall_at_5,
        summary_file=args.summary_file,
    )
    if failures:
        print(f"Retrieval gate failed: {'; '.join(failures)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
