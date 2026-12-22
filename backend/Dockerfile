FROM python:3.12-slim

RUN pip install --no-cache-dir uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

COPY pyproject.toml uv.lock .python-version ./
RUN python -m venv /app/.venv \
    && uv export --frozen --no-dev --no-hashes --no-emit-project -o /tmp/requirements.txt \
    && grep -vE '^(nvidia-|cuda-|triton==|torch==|[[:space:]]*#)' /tmp/requirements.txt > /tmp/requirements-cpu.txt \
    && split -n l/3 -d /tmp/requirements-cpu.txt /tmp/req_

RUN --mount=type=cache,target=/root/.cache/pip \
    /app/.venv/bin/pip install --retries 10 --timeout 120 --no-deps -r /tmp/req_00

RUN --mount=type=cache,target=/root/.cache/pip \
    /app/.venv/bin/pip install --retries 10 --timeout 120 --no-deps -r /tmp/req_01

RUN --mount=type=cache,target=/root/.cache/pip \
    /app/.venv/bin/pip install --retries 10 --timeout 120 --no-deps -r /tmp/req_02

RUN --mount=type=cache,target=/root/.cache/pip \
    (/app/.venv/bin/pip install --retries 10 --timeout 120 --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==2.15.*" \
        || /app/.venv/bin/pip install --retries 10 --timeout 120 --no-deps --index-url https://download.pytorch.org/whl/cpu torch) \
    && rm -f /tmp/requirements.txt /tmp/requirements-cpu.txt /tmp/req_*

COPY config.py main.py database.py ./
COPY routes ./routes
COPY model ./model
COPY rag_components ./rag_components
COPY tool ./tool
COPY logger ./logger
COPY exception ./exception
COPY static ./static
COPY knowledge ./knowledge

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/logs /app/data /app/vector_db /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app/logs /app/vector_db /app/data /home/appuser/.cache

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
