from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import sys
from typing import Any

SECRET_PATTERN_SPECS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("api_key", re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE), r"\1[REDACTED]"),
    ("api_key", re.compile(r"\b(?:gsk|hf|sk-lf|pk-lf|sk)[_-][A-Za-z0-9_\-]{8,}\b"), "[REDACTED]"),
    ("api_key", re.compile(r"((?:GROQ_API|API_KEY|SECRET_KEY|TOKEN|PASSWORD|X-API-Key)\s*[=:]\s*)[^\s,;\"']+", re.IGNORECASE), r"\1[REDACTED]"),
    ("api_key", re.compile(r"(https?://)[^/\s:@]+:[^/\s@]+@"), r"\1[REDACTED]@"),
    ("host_path", re.compile(r"[A-Za-z]:\\Users\\[^\s\"']+"), "[REDACTED_PATH]"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("phone", re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(?\d{3}\)?[\s.\-]?)\d{3}[\s.\-]?\d{4}\b"), "[REDACTED_PHONE]"),
)

_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (pattern, repl) for _category, pattern, repl in SECRET_PATTERN_SPECS
]

_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[REDACTED_IP]"),
]


def redact_text(value: str) -> str:
    """Scrub API keys, bearer tokens, URL credentials, host paths, emails, and phones before logging or storing."""
    scrubbed = value
    for pattern, repl in _SECRET_PATTERNS:
        scrubbed = pattern.sub(repl, scrubbed)
    return scrubbed


def scrub_pii(value: str) -> str:
    """Remove secrets, host paths, emails, phone numbers, and IPs before online-eval/golden storage."""
    scrubbed = redact_text(value)
    for pattern, repl in _PII_PATTERNS:
        scrubbed = pattern.sub(repl, scrubbed)
    return scrubbed


class JsonLogFormatter(logging.Formatter):
    """Render log records as single-line JSON to stdout with secret/PII redaction."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", None),
            "stage": getattr(record, "stage", None),
            "duration_ms": getattr(record, "duration_ms", None),
            "outcome": getattr(record, "outcome", None),
            "message": redact_text(record.getMessage()),
        }
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            for key, val in extra_fields.items():
                payload[key] = redact_text(val) if isinstance(val, str) else val
        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info))
        return json.dumps({k: v for k, v in payload.items() if v is not None}, ensure_ascii=True)


def log_stage(
    log: logging.Logger,
    *,
    request_id: str,
    stage: str,
    duration_ms: float,
    outcome: str,
    message: str = "",
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """Emit a redacted JSON stage event carrying request_id, stage, duration_ms, and outcome."""
    detail = f" {message}" if message else ""
    extra_text = " ".join(f"{k}={v}" for k, v in fields.items() if v is not None)
    text = f"request_id={request_id} stage={stage} duration_ms={duration_ms:.2f} outcome={outcome}{detail}"
    if extra_text:
        text = f"{text} {extra_text}"
    log.log(
        level,
        redact_text(text),
        extra={
            "request_id": request_id,
            "stage": stage,
            "duration_ms": round(duration_ms, 2),
            "outcome": outcome,
            "extra_fields": fields,
        },
    )


def _configure_logging() -> None:
    root = logging.getLogger()
    if any(isinstance(getattr(h, "formatter", None), JsonLogFormatter) for h in root.handlers):
        return

    formatter = JsonLogFormatter()
    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setFormatter(formatter)
    handlers: list[logging.Handler] = [stdout_handler]

    log_dir = Path(os.getcwd()) / "logs"
    try:
        stamp = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"
        target_dir = log_dir / stamp
        target_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(target_dir / stamp, encoding="utf-8")
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)
    except OSError:
        pass

    root.handlers.clear()
    for handler in handlers:
        root.addHandler(handler)
    root.setLevel(logging.INFO)


_configure_logging()
