from hashlib import sha256
import os
from pathlib import Path
import secrets

from dotenv import load_dotenv
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader

from logger.logger import logging

logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env", override=False)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(
    request: Request,
    x_api_key: str | None = Depends(api_key_header),
) -> None:
    """Validate incoming X-API-Key header against API_KEY from the environment."""
    expected_key = os.getenv("API_KEY", "").strip()
    if not expected_key:
        logger.error("API_KEY is not configured; rejecting protected request")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="API key authentication is not configured",
        )

    provided_key = x_api_key.strip() if isinstance(x_api_key, str) else ""
    if not provided_key:
        logger.warning("Rejected request path=%s: missing X-API-Key header", request.url.path)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    if not secrets.compare_digest(provided_key.encode("utf-8"), expected_key.encode("utf-8")):
        logger.warning("Rejected request path=%s: invalid X-API-Key header", request.url.path)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    # Store only a non-reversible digest so rate limiting isolates keys without exposing raw secrets.
    request.state.api_key_id = f"api_key:{sha256(provided_key.encode('utf-8')).hexdigest()}"
