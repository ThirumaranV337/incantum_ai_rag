from fastapi import APIRouter, HTTPException, Query, Request

from logger.logger import logging
from model.ask_router_models import replay

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ask", tags=["ask"])


@router.post("/", response_model=replay)
async def ask_question(
    request: Request,
    question: str | None = Query(None, description="Ask any question about our company"),
) -> replay:
    """Retrieve relevant company document chunks for the user's question."""
    request_id = getattr(request.state, "request_id", None)
    if not request_id:
        logger.error("Missing request_id on request.state in /ask/")
        raise HTTPException(status_code=500, detail="Missing request ID")

    if not question or not question.strip():
        logger.warning("request_id=%s invalid empty question", request_id)
        raise HTTPException(status_code=422, detail="Question must not be empty")

    logger.info("request_id=%s processing /ask/ question_len=%d", request_id, len(question))

    vectorstore = request.app.state.vectorstore
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    documents = retriever.invoke(question)

    return replay(
        request_id=request_id,
        question=question,
        retrieved_documents=[doc.page_content for doc in documents],
    )