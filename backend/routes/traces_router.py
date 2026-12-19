from collections import defaultdict
from html import escape
import json
import math
import os
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from sqlmodel import Session, col, select

from config import get_settings
from database import get_session
from logger.logger import log_stage, logging, redact_text, scrub_pii
from model.trace_models import (
    AlertItem,
    FeedbackRecord,
    OnlineEvalOut,
    OnlineEvalRecord,
    StageStats,
    TraceQueryResponse,
    TraceSpanOut,
    TraceSpanRecord,
)
from routes.auth import verify_api_key

router = APIRouter(prefix="/traces", tags=["traces"], dependencies=[Depends(verify_api_key)])
logger = logging.getLogger(__name__)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, math.ceil(q * len(ordered)) - 1)
    return round(ordered[min(rank, len(ordered) - 1)], 2)


def evaluate_alerts(
    *,
    error_rate: float,
    total_requests: int,
    max_p95_ms: float,
    avg_cost_per_query_usd: float,
    feedback_total: int,
    feedback_up_ratio: float,
    settings: Any,
) -> list[AlertItem]:
    """Evaluate threshold alert rules across recent trace metrics."""
    max_err = float(getattr(settings, "alert_max_error_rate", 0.10))
    max_p95 = float(getattr(settings, "alert_max_p95_ms", 5000.0))
    max_cost = float(getattr(settings, "alert_max_cost_per_query_usd", 0.005))
    min_up = float(getattr(settings, "alert_min_feedback_up_ratio", 0.60))

    alerts: list[AlertItem] = []
    if total_requests > 0 and error_rate > max_err:
        alerts.append(
            AlertItem(
                rule="error_rate",
                severity="critical",
                message=f"Error rate {error_rate:.1%} exceeded threshold {max_err:.1%}",
                value=round(error_rate, 4),
                threshold=max_err,
            )
        )
    if max_p95_ms > max_p95:
        alerts.append(
            AlertItem(
                rule="p95_latency_ms",
                severity="warning",
                message=f"Stage p95 latency {max_p95_ms:.1f} ms exceeded {max_p95:.1f} ms",
                value=round(max_p95_ms, 2),
                threshold=max_p95,
            )
        )
    if total_requests > 0 and avg_cost_per_query_usd > max_cost:
        alerts.append(
            AlertItem(
                rule="cost_per_query_usd",
                severity="warning",
                message=(
                    f"Average cost ${avg_cost_per_query_usd:.5f}/query exceeded "
                    f"${max_cost:.5f}"
                ),
                value=round(avg_cost_per_query_usd, 6),
                threshold=max_cost,
            )
        )
    if feedback_total >= 3 and feedback_up_ratio < min_up:
        alerts.append(
            AlertItem(
                rule="feedback_up_ratio",
                severity="warning",
                message=(
                    f"Feedback approval {feedback_up_ratio:.1%} dropped below "
                    f"{min_up:.1%}"
                ),
                value=round(feedback_up_ratio, 4),
                threshold=min_up,
            )
        )
    return alerts


def check_and_log_alerts(session: Session, settings: Any, trigger_request_id: str) -> list[AlertItem]:
    """Compute recent alerts against SQLite spans/feedback and emit redacted JSON alert logs."""
    rows = list(session.exec(select(TraceSpanRecord).order_by(col(TraceSpanRecord.id).desc()).limit(200)).all())
    fb_rows = list(session.exec(select(FeedbackRecord).order_by(col(FeedbackRecord.id).desc()).limit(200)).all())

    request_ids = {r.request_id for r in rows}
    error_requests = {r.request_id for r in rows if r.outcome == "error"}
    total_requests = len(request_ids)
    error_rate = (len(error_requests) / total_requests) if total_requests else 0.0

    by_stage: dict[str, list[float]] = defaultdict(list)
    by_req_ms: dict[str, float] = defaultdict(float)
    total_cost = 0.0
    for r in rows:
        by_stage[r.stage].append(r.duration_ms)
        by_req_ms[r.request_id] += r.duration_ms
        total_cost += r.estimated_cost_usd
    max_p95 = max((_percentile(durs, 0.95) for durs in by_stage.values()), default=0.0)
    e2e_p95 = _percentile(list(by_req_ms.values()), 0.95)
    avg_cost = (total_cost / total_requests) if total_requests else 0.0
    up_cnt = sum(1 for f in fb_rows if f.vote == "up")
    fb_total = len(fb_rows)
    up_ratio = (up_cnt / fb_total) if fb_total else 1.0

    alerts = evaluate_alerts(
        error_rate=error_rate,
        total_requests=total_requests,
        max_p95_ms=max(max_p95, e2e_p95),
        avg_cost_per_query_usd=avg_cost,
        feedback_total=fb_total,
        feedback_up_ratio=up_ratio,
        settings=settings,
    )
    for alert in alerts:
        log_stage(
            logger,
            request_id=trigger_request_id,
            stage="alert",
            duration_ms=0.0,
            outcome="alert",
            level=logging.ERROR if alert.severity == "critical" else logging.WARNING,
            rule=alert.rule,
            severity=alert.severity,
            value=alert.value,
            threshold=alert.threshold,
            message=alert.message,
        )
    return alerts


@router.get("/", response_model=TraceQueryResponse)
async def list_traces(
    request: Request,
    request_id: str | None = Query(default=None, description="Filter spans by exact request_id"),
    limit: int = Query(default=100, ge=1, le=500, description="Maximum recent spans to return"),
    session: Session = Depends(get_session),
) -> TraceQueryResponse:
    """Query recent per-stage trace spans, dashboard KPIs, alerts, and sampled online evals."""
    current_rid = getattr(request.state, "request_id", None)
    if not current_rid:
        raise HTTPException(status_code=500, detail="Missing request ID")

    stmt = select(TraceSpanRecord).order_by(col(TraceSpanRecord.id).desc()).limit(limit)
    if request_id and request_id.strip():
        stmt = (
            select(TraceSpanRecord)
            .where(col(TraceSpanRecord.request_id) == request_id.strip())
            .order_by(col(TraceSpanRecord.id).asc())
            .limit(limit)
        )

    rows = list(session.exec(stmt).all())
    by_stage: dict[str, list[TraceSpanRecord]] = defaultdict(list)
    request_ids: set[str] = set()
    error_requests: set[str] = set()
    cache_hits = 0
    top_scores: list[float] = []
    min_scores: list[float] = []
    spreads: list[float] = []

    for row in rows:
        by_stage[row.stage].append(row)
        request_ids.add(row.request_id)
        if row.outcome == "error":
            error_requests.add(row.request_id)
        if row.stage == "cache" and row.outcome == "hit":
            cache_hits += 1
        meta = row.metadata_json or {}
        if isinstance(meta.get("score_spread"), (int, float)):
            spreads.append(float(meta["score_spread"]))
            if isinstance(meta.get("top_score"), (int, float)):
                top_scores.append(float(meta["top_score"]))
            if isinstance(meta.get("min_score"), (int, float)):
                min_scores.append(float(meta["min_score"]))

    stage_summary: dict[str, StageStats] = {}
    for stage_name, items in by_stage.items():
        durations = [item.duration_ms for item in items]
        stage_summary[stage_name] = StageStats(
            count=len(items),
            p50_ms=_percentile(durations, 0.50),
            p95_ms=_percentile(durations, 0.95),
            total_tokens=sum(item.total_tokens for item in items),
            total_cost_usd=round(sum(item.estimated_cost_usd for item in items), 8),
        )

    slowest_stage = (
        max(stage_summary.items(), key=lambda kv: kv[1].p95_ms)[0]
        if stage_summary
        else None
    )

    total_requests = len(request_ids)
    error_count = len(error_requests)
    error_rate = round(error_count / total_requests, 4) if total_requests else 0.0
    total_tokens = sum(item.total_tokens for item in rows)
    total_cost_usd = round(sum(item.estimated_cost_usd for item in rows), 8)
    avg_cost = round(total_cost_usd / total_requests, 8) if total_requests else 0.0
    cache_hit_rate = round(cache_hits / total_requests, 4) if total_requests else 0.0

    score_spread_summary: dict[str, float] = (
        {
            "avg_top": round(sum(top_scores) / len(top_scores), 4) if top_scores else 0.0,
            "avg_min": round(sum(min_scores) / len(min_scores), 4) if min_scores else 0.0,
            "mean_spread": round(sum(spreads) / len(spreads), 4),
        }
        if spreads
        else {}
    )

    fb_rows = list(session.exec(select(FeedbackRecord).order_by(col(FeedbackRecord.id).desc()).limit(500)).all())
    up_cnt = sum(1 for f in fb_rows if f.vote == "up")
    down_cnt = sum(1 for f in fb_rows if f.vote == "down")
    fb_total = up_cnt + down_cnt
    up_ratio = round(up_cnt / fb_total, 4) if fb_total else 1.0
    feedback_counts: dict[str, int | float] = {
        "up": up_cnt,
        "down": down_cnt,
        "total": fb_total,
        "up_ratio": up_ratio if fb_total else 0.0,
    }

    settings = getattr(request.app.state, "settings", None) or get_settings()
    by_req_ms: dict[str, float] = defaultdict(float)
    for row in rows:
        by_req_ms[row.request_id] += row.duration_ms
    end_to_end_p95_ms = _percentile(list(by_req_ms.values()), 0.95)
    max_stage_p95 = max((s.p95_ms for s in stage_summary.values()), default=0.0)
    alerts = evaluate_alerts(
        error_rate=error_rate,
        total_requests=total_requests,
        max_p95_ms=max(max_stage_p95, end_to_end_p95_ms),
        avg_cost_per_query_usd=avg_cost,
        feedback_total=fb_total,
        feedback_up_ratio=up_ratio,
        settings=settings,
    )

    sample_rows = list(
        session.exec(select(OnlineEvalRecord).order_by(col(OnlineEvalRecord.created_at).desc()).limit(25)).all()
    )
    sampled_evals = [
        OnlineEvalOut(
            request_id=s.request_id,
            sample_reason=s.sample_reason,
            scrubbed_question=s.scrubbed_question,
            feedback_vote=s.feedback_vote,
            judge_model=s.judge_model,
            judge_correctness=s.judge_correctness,
            judge_groundedness=s.judge_groundedness,
            judge_relevance=s.judge_relevance,
            judge_reason=s.judge_reason,
            created_at=s.created_at,
        )
        for s in sample_rows
    ]

    spans = [
        TraceSpanOut(
            request_id=row.request_id,
            stage=row.stage,
            model=row.model,
            duration_ms=round(row.duration_ms, 2),
            prompt_tokens=row.prompt_tokens,
            completion_tokens=row.completion_tokens,
            total_tokens=row.total_tokens,
            estimated_cost_usd=row.estimated_cost_usd,
            outcome=row.outcome,
            redacted_input=redact_text(row.redacted_input) if row.redacted_input else None,
            metadata_json=row.metadata_json,
            created_at=row.created_at,
        )
        for row in rows
    ]

    logger.info("request_id=%s queried_traces count=%d alerts=%d", current_rid, len(spans), len(alerts))
    return TraceQueryResponse(
        request_id=current_rid,
        filter_request_id=request_id.strip() if request_id and request_id.strip() else None,
        total_spans=len(spans),
        slowest_stage=slowest_stage,
        end_to_end_p95_ms=end_to_end_p95_ms,
        total_requests=total_requests,
        error_count=error_count,
        error_rate=error_rate,
        total_tokens=total_tokens,
        total_cost_usd=total_cost_usd,
        avg_cost_per_query_usd=avg_cost,
        cache_hits=cache_hits,
        cache_hit_rate=cache_hit_rate,
        retrieval_score_spread=score_spread_summary,
        feedback_counts=feedback_counts,
        alerts=alerts,
        sampled_evals=sampled_evals,
        stage_summary=stage_summary,
        spans=spans,
    )


@router.get("/golden-candidates")
async def export_golden_candidates(
    request: Request,
    limit: int = Query(default=25, ge=1, le=200),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Return PII-scrubbed sampled traces & negative-feedback queries ready for golden-set curation."""
    current_rid = getattr(request.state, "request_id", None) or ""
    samples = list(
        session.exec(select(OnlineEvalRecord).order_by(col(OnlineEvalRecord.created_at).desc()).limit(limit)).all()
    )
    items = [
        {
            "request_id": s.request_id,
            "sample_reason": s.sample_reason,
            "question": scrub_pii(s.scrubbed_question),
            "answer_preview": scrub_pii(s.scrubbed_answer),
            "feedback_vote": s.feedback_vote,
            "judge_correctness": s.judge_correctness,
            "judge_groundedness": s.judge_groundedness,
            "judge_relevance": s.judge_relevance,
        }
        for s in samples
    ]
    return {"request_id": current_rid, "count": len(items), "items": items}


@router.post("/score-samples")
async def score_online_samples(
    request: Request,
    limit: int = Query(default=5, ge=1, le=20),
    judge_model: str = Query(default="qwen/qwen3.8-27b"),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Score unjudged PII-scrubbed OnlineEvalRecord entries using the configured judge model."""
    current_rid = getattr(request.state, "request_id", None) or ""
    api_key = os.getenv("GROQ_API", "").strip()
    if not api_key:
        raise HTTPException(status_code=500, detail="GROQ_API is not configured")

    samples = list(
        session.exec(
            select(OnlineEvalRecord)
            .where(col(OnlineEvalRecord.judge_correctness).is_(None))
            .order_by(col(OnlineEvalRecord.created_at).desc())
            .limit(limit)
        ).all()
    )
    if not samples:
        return {"request_id": current_rid, "scored": 0, "judge_model": judge_model}

    base_url = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip() or "https://api.groq.com/openai/v1"
    llm = ChatOpenAI(model=judge_model, base_url=base_url, api_key=api_key, temperature=0)  # type: ignore[arg-type]

    scored = 0
    for sample in samples:
        prompt = (
            "Score the assistant answer on 1-5 for groundedness and relevance (and correctness if inferable from the answer quality). "
            'Return strict JSON: {"correctness":int,"groundedness":int,"relevance":int,"reason":str}.\n\n'
            f"Question: {sample.scrubbed_question}\nAnswer: {sample.scrubbed_answer}"
        )
        try:
            resp = await run_in_threadpool(
                llm.invoke,
                [
                    SystemMessage(content="You are an impartial RAG quality judge. Return JSON only."),
                    HumanMessage(content=prompt),
                ],
            )
            raw = str(getattr(resp, "content", resp)).strip()
            start, end = raw.find("{"), raw.rfind("}")
            parsed = json.loads(raw[start : end + 1] if start != -1 and end > start else raw)
            sample.judge_model = judge_model
            sample.judge_correctness = max(1, min(5, int(parsed.get("correctness", 3))))
            sample.judge_groundedness = max(1, min(5, int(parsed.get("groundedness", 3))))
            sample.judge_relevance = max(1, min(5, int(parsed.get("relevance", 3))))
            sample.judge_reason = str(parsed.get("reason", ""))[:240]
            session.add(sample)
            scored += 1
        except Exception as exc:
            logger.warning("request_id=%s online sample judge failed sample_id=%s err=%s", current_rid, sample.request_id, exc)
    session.commit()
    return {"request_id": current_rid, "scored": scored, "judge_model": judge_model}


@router.get("/ui", response_class=HTMLResponse)
async def traces_query_page(
    request: Request,
    request_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    session: Session = Depends(get_session),
) -> HTMLResponse:
    """Observability dashboard displaying KPIs, alerts, stage stats, feedback, online samples, and spans."""
    data = await list_traces(request=request, request_id=request_id, limit=limit, session=session)
    alert_html = (
        "".join(
            f"<div class='alert {escape(a.severity)}'><strong>[{escape(a.severity.upper())}] {escape(a.rule)}:</strong> {escape(a.message)}</div>"
            for a in data.alerts
        )
        or "<div class='alert ok'>All threshold checks OK (error rate, P95 latency, cost/query, feedback ratio).</div>"
    )
    spread_text = (
        f"{data.retrieval_score_spread.get('mean_spread', 0.0):.4f} "
        f"(top {data.retrieval_score_spread.get('avg_top', 0.0):.2f} / min {data.retrieval_score_spread.get('avg_min', 0.0):.2f})"
        if data.retrieval_score_spread
        else "n/a"
    )
    fb_up = int(data.feedback_counts.get("up", 0))
    fb_down = int(data.feedback_counts.get("down", 0))

    summary_rows = "".join(
        f"<tr><td>{escape(stage)}</td><td>{st.count}</td><td>{st.p50_ms:.2f}</td>"
        f"<td>{st.p95_ms:.2f}</td><td>{st.total_tokens}</td><td>${st.total_cost_usd:.6f}</td></tr>"
        for stage, st in data.stage_summary.items()
    )
    sample_rows = "".join(
        f"<tr><td><code>{escape(s.request_id)}</code></td><td>{escape(s.sample_reason)}</td>"
        f"<td>{escape(s.feedback_vote or '-')}</td>"
        f"<td>{escape(str(s.judge_correctness) if s.judge_correctness else '-')} / "
        f"{escape(str(s.judge_groundedness) if s.judge_groundedness else '-')} / "
        f"{escape(str(s.judge_relevance) if s.judge_relevance else '-')}</td>"
        f"<td>{escape(s.scrubbed_question[:90])}</td></tr>"
        for s in data.sampled_evals
    )
    span_rows = "".join(
        f"<tr><td><code>{escape(s.request_id)}</code></td><td>{escape(s.stage)}</td>"
        f"<td>{escape(s.model)}</td><td>{s.duration_ms:.2f}</td><td>{s.prompt_tokens}/{s.completion_tokens}</td>"
        f"<td>${s.estimated_cost_usd:.6f}</td><td>{escape(s.outcome)}</td>"
        f"<td>{escape(s.redacted_input or '')}</td></tr>"
        for s in data.spans
    )
    filter_val = escape(data.filter_request_id or "")
    slowest = escape(data.slowest_stage or "n/a")
    max_p95 = max((s.p95_ms for s in data.stage_summary.values()), default=0.0)
    html_body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Incantum Observability Dashboard</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1160px;margin:24px auto;padding:0 16px;background:#0b1220;color:#e2e8f0}}
h1,h2{{color:#93c5fd}} table{{width:100%;border-collapse:collapse;margin:12px 0 24px;font-size:13px}}
th,td{{border:1px solid #334155;padding:6px 8px;text-align:left}} th{{background:#1e293b}}
input,button{{padding:6px 10px;border-radius:4px;border:1px solid #475569;background:#0f172a;color:#f8fafc}}
button{{background:#2563eb;border-color:#2563eb;cursor:pointer}} code{{color:#bae6fd}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:14px 0}}
.card{{background:#111c33;border:1px solid #26354f;border-radius:8px;padding:10px 12px}}
.card .lbl{{font-size:11px;color:#94a3b8;text-transform:uppercase}} .card .val{{font-size:18px;font-weight:700;margin-top:4px}}
.alert{{padding:10px 12px;border-radius:6px;margin:8px 0;font-size:13px}}
.alert.ok{{background:#052e16;border:1px solid #166534;color:#86efac}}
.alert.warning{{background:#451a03;border:1px solid #b45309;color:#fde68a}}
.alert.critical{{background:#450a0a;border:1px solid #dc2626;color:#fecaca}}
</style></head><body>
<h1>SQLite Pipeline Trace Inspector &amp; Observability Dashboard</h1>
<form method="get" action="/traces/ui">
  <input type="text" name="request_id" placeholder="Filter by request_id..." value="{filter_val}" size="40" />
  <button type="submit">Filter</button> <a href="/traces/ui" style="color:#93c5fd;margin-left:8px">Reset</a>
</form>
{alert_html}
<div class="kpis">
  <div class="card"><div class="lbl">Requests</div><div class="val">{data.total_requests}</div></div>
  <div class="card"><div class="lbl">Error Rate</div><div class="val">{data.error_rate:.1%} ({data.error_count})</div></div>
  <div class="card"><div class="lbl">End-to-End P95</div><div class="val">{data.end_to_end_p95_ms:.1f} ms <span style="font-size:12px;color:#94a3b8">(peak stage: {slowest} {max_p95:.1f} ms)</span></div></div>
  <div class="card"><div class="lbl">Tokens / Cost</div><div class="val">{data.total_tokens} / ${data.total_cost_usd:.5f}</div></div>
  <div class="card"><div class="lbl">Cache Hits</div><div class="val">{data.cache_hits} ({data.cache_hit_rate:.1%})</div></div>
  <div class="card"><div class="lbl">Feedback 👍 / 👎</div><div class="val">{fb_up} / {fb_down}</div></div>
  <div class="card"><div class="lbl">Score Spread</div><div class="val" style="font-size:14px">{spread_text}</div></div>
</div>
<h2>Per-Stage Summary</h2>
<table><thead><tr><th>Stage</th><th>Spans</th><th>p50 (ms)</th><th>p95 (ms)</th><th>Tokens</th><th>Est. Cost</th></tr></thead>
<tbody>{summary_rows or '<tr><td colspan="6">No trace spans recorded yet.</td></tr>'}</tbody></table>
<h2>Online Eval Sample Queue (PII Scrubbed)</h2>
<table><thead><tr><th>Request ID</th><th>Reason</th><th>Feedback</th><th>Judge (C/G/R)</th><th>Scrubbed Question</th></tr></thead>
<tbody>{sample_rows or '<tr><td colspan="5">No sampled traces recorded yet.</td></tr>'}</tbody></table>
<h2>Recent Spans (Secrets &amp; Paths Redacted)</h2>
<table><thead><tr><th>Request ID</th><th>Stage</th><th>Model</th><th>Duration (ms)</th><th>Prompt/Comp Tokens</th><th>Est. Cost</th><th>Outcome</th><th>Input Preview</th></tr></thead>
<tbody>{span_rows or '<tr><td colspan="8">No spans recorded yet.</td></tr>'}</tbody></table>
</body></html>"""
    return HTMLResponse(content=html_body)
