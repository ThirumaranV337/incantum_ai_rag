from collections import defaultdict
from html import escape
import math

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from sqlmodel import Session, col, select

from database import get_session
from logger.logger import logging, redact_text
from model.trace_models import StageStats, TraceQueryResponse, TraceSpanOut, TraceSpanRecord

router = APIRouter(prefix="/traces", tags=["traces"])
logger = logging.getLogger(__name__)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, math.ceil(q * len(ordered)) - 1)
    return round(ordered[min(rank, len(ordered) - 1)], 2)


@router.get("/", response_model=TraceQueryResponse)
async def list_traces(
    request: Request,
    request_id: str | None = Query(default=None, description="Filter spans by exact request_id"),
    limit: int = Query(default=100, ge=1, le=500, description="Maximum recent spans to return"),
    session: Session = Depends(get_session),
) -> TraceQueryResponse:
    """Query recent per-stage trace spans and p50/p95 stage statistics from SQLite."""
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
    for row in rows:
        by_stage[row.stage].append(row)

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
            created_at=row.created_at,
        )
        for row in rows
    ]

    logger.info("request_id=%s queried_traces count=%d", current_rid, len(spans))
    return TraceQueryResponse(
        request_id=current_rid,
        filter_request_id=request_id.strip() if request_id and request_id.strip() else None,
        total_spans=len(spans),
        slowest_stage=slowest_stage,
        stage_summary=stage_summary,
        spans=spans,
    )


@router.get("/ui", response_class=HTMLResponse)
async def traces_query_page(
    request: Request,
    request_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    session: Session = Depends(get_session),
) -> HTMLResponse:
    """Lightweight SQLite trace inspector UI with request_id filtering and stage summary."""
    data = await list_traces(request=request, request_id=request_id, limit=limit, session=session)
    summary_rows = "".join(
        f"<tr><td>{escape(stage)}</td><td>{st.count}</td><td>{st.p50_ms:.2f}</td>"
        f"<td>{st.p95_ms:.2f}</td><td>{st.total_tokens}</td><td>${st.total_cost_usd:.6f}</td></tr>"
        for stage, st in data.stage_summary.items()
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
    html_body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Incantum Trace Inspector</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;background:#0b1220;color:#e2e8f0}}
h1,h2{{color:#93c5fd}} table{{width:100%;border-collapse:collapse;margin:12px 0 24px;font-size:13px}}
th,td{{border:1px solid #334155;padding:6px 8px;text-align:left}} th{{background:#1e293b}}
input,button{{padding:6px 10px;border-radius:4px;border:1px solid #475569;background:#0f172a;color:#f8fafc}}
button{{background:#2563eb;border-color:#2563eb;cursor:pointer}} code{{color:#bae6fd}}
</style></head><body>
<h1>SQLite Pipeline Trace Inspector</h1>
<form method="get" action="/traces/ui">
  <input type="text" name="request_id" placeholder="Filter by request_id..." value="{filter_val}" size="40" />
  <button type="submit">Filter</button> <a href="/traces/ui" style="color:#93c5fd;margin-left:8px">Reset</a>
</form>
<p>Total spans: <strong>{data.total_spans}</strong> | Slowest stage (by p95): <strong>{slowest}</strong></p>
<h2>Per-Stage Summary</h2>
<table><thead><tr><th>Stage</th><th>Spans</th><th>p50 (ms)</th><th>p95 (ms)</th><th>Tokens</th><th>Est. Cost</th></tr></thead>
<tbody>{summary_rows or '<tr><td colspan="6">No trace spans recorded yet.</td></tr>'}</tbody></table>
<h2>Recent Spans (Secrets &amp; Paths Redacted)</h2>
<table><thead><tr><th>Request ID</th><th>Stage</th><th>Model</th><th>Duration (ms)</th><th>Prompt/Comp Tokens</th><th>Est. Cost</th><th>Outcome</th><th>Input Preview</th></tr></thead>
<tbody>{span_rows or '<tr><td colspan="8">No spans recorded yet.</td></tr>'}</tbody></table>
</body></html>"""
    return HTMLResponse(content=html_body)
