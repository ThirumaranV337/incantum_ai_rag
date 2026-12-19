import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Request, status
from fastapi.responses import JSONResponse, Response
from slowapi import Limiter
from slowapi.util import get_remote_address

from logger.logger import logging

logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env", override=False)

DEFAULT_ASK_RATE_LIMIT = "10/minute"


def get_api_key_rate_limit_key(request: Request) -> str:
    """Identify rate-limit buckets by the authenticated API key digest."""
    api_key_id = getattr(getattr(request, "state", None), "api_key_id", None)
    if isinstance(api_key_id, str) and api_key_id:
        return api_key_id
    return get_remote_address(request)


def get_ask_rate_limit() -> str:
    """Resolve the configured /ask/ rate limit string from the environment."""
    return os.getenv("RATE_LIMIT_ASK", DEFAULT_ASK_RATE_LIMIT).strip() or DEFAULT_ASK_RATE_LIMIT


def is_ask_rate_limit_exempt(request: Request) -> bool:
    """Return True when rate limiting is disabled via settings or environment."""
    app = getattr(request, "app", None)
    settings = getattr(getattr(app, "state", None), "settings", None)
    if settings is not None and hasattr(settings, "rate_limit_enabled"):
        return not bool(settings.rate_limit_enabled)
    raw = os.getenv("RATE_LIMIT_ENABLED", "true").strip().lower()
    return raw not in ("1", "true", "yes")


limiter = Limiter(key_func=get_api_key_rate_limit_key, headers_enabled=True)


def rate_limit_exceeded_handler(request: Request, exc: Exception) -> Response:
    """Return HTTP 429 Too Many Requests with a clear error message and rate-limit headers."""
    request_id = getattr(getattr(request, "state", None), "request_id", "")
    limit_detail = str(getattr(exc, "detail", "") or "").strip()
    logger.warning(
        "request_id=%s rate limit exceeded path=%s limit=%s",
        request_id,
        request.url.path,
        limit_detail or "configured limit",
    )

    detail_msg = (
        f"Rate limit exceeded ({limit_detail}). Too many requests; please wait and try again."
        if limit_detail
        else "Rate limit exceeded. Too many requests; please wait and try again."
    )
    response: Response = JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={"detail": detail_msg},
    )

    app_limiter = getattr(getattr(getattr(request, "app", None), "state", None), "limiter", limiter)
    view_rate_limit = getattr(getattr(request, "state", None), "view_rate_limit", None)
    if app_limiter is not None and view_rate_limit is not None:
        response = app_limiter._inject_headers(response, view_rate_limit)
    return response
