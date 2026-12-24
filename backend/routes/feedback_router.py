from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from sqlmodel import Session, select

from config import get_settings
from database import get_session
from logger.logger import log_stage, logging, scrub_pii
from model.trace_models import (
    FeedbackRecord,
    FeedbackRequest,
    FeedbackResponse,
    OnlineEvalRecord,
    TraceSpanRecord,
)
from routes.auth import verify_api_key
from routes.traces_router import schedule_background_online_eval

router = APIRouter(prefix="/feedback", tags=["feedback"], dependencies=[Depends(verify_api_key)])
logger = logging.getLogger(__name__)


@router.post("/", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
async def submit_feedback(
    payload: FeedbackRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    session: Session = Depends(get_session),
) -> FeedbackResponse:
    """Record thumbs-up / thumbs-down user feedback and flag downvoted traces for online eval."""
    current_rid = getattr(request.state, "request_id", None)
    if not current_rid:
        raise HTTPException(status_code=500, detail="Missing request ID")

    target_rid = payload.request_id.strip()
    clean_comment = scrub_pii(payload.comment.strip())[:300] if payload.comment and payload.comment.strip() else None

    record = FeedbackRecord(
        request_id=target_rid,
        vote=payload.vote,
        comment=clean_comment,
    )
    session.add(record)

    sampled = False
    should_judge = False
    existing_sample = session.exec(
        select(OnlineEvalRecord).where(OnlineEvalRecord.request_id == target_rid)
    ).first()
    if existing_sample is not None:
        existing_sample.feedback_vote = payload.vote
        session.add(existing_sample)
        sampled = True
        should_judge = payload.vote == "down" and existing_sample.judge_correctness is None
    elif payload.vote == "down":
        spans = list(
            session.exec(
                select(TraceSpanRecord).where(TraceSpanRecord.request_id == target_rid)
            ).all()
        )
        question_prev = next((s.redacted_input for s in spans if s.redacted_input), "") or ""
        answer_prev = next(
            ((s.metadata_json or {}).get("answer_preview", "") for s in spans if (s.metadata_json or {}).get("answer_preview")),
            "",
        )
        session.add(
            OnlineEvalRecord(
                request_id=target_rid,
                sample_reason="negative_feedback",
                scrubbed_question=scrub_pii(question_prev),
                scrubbed_answer=scrub_pii(str(answer_prev)),
                feedback_vote="down",
            )
        )
        sampled = True
        should_judge = True

    session.commit()
    if should_judge:
        settings = getattr(request.app.state, "settings", None) or get_settings(strict_prod=False)
        schedule_background_online_eval(
            background_tasks,
            request_id=target_rid,
            settings=settings,
            session=session,
        )
    log_stage(
        logger,
        request_id=current_rid,
        stage="feedback",
        duration_ms=0.0,
        outcome="ok",
        target_request_id=target_rid,
        vote=payload.vote,
        sampled=sampled,
    )
    return FeedbackResponse(request_id=target_rid, vote=payload.vote, sampled=sampled)
