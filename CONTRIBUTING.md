# Contributing to Incantum AI RAG

Thank you for contributing to the Incantum AI RAG Assistant.

## Core Rule

**Update [README.md](README.md) whenever behavior or configuration changes.**
This includes any addition, removal, or modification of:
- API endpoints, request/response schemas, authentication, or rate limits
- Environment variables (`.env`, `.env.dev`, `.env.prod`) or Docker Compose settings
- Retrieval, chunking, reranking, caching, or evaluation behavior
- Developer commands, dependencies, or verification steps

## Development Guidelines

1. **Package Management:**
   - Use `uv` only for Python dependencies and commands inside `backend/` (`uv sync`, `uv run ...`). Ask before adding dependencies to `backend/pyproject.toml`.
   - Use `npm` inside `frontend/`.
2. **Security & Privacy:**
   - Never hardcode API keys, secrets, or host-specific absolute paths in source files or frontend code.
   - Never commit `.env` files or raw credentials.
   - Pass untrusted text through `redact_text()` / `scrub_pii()` before writing logs, trace spans, or evaluation exports.
3. **Code Quality & Verification:**
   - Keep route handlers async in `backend/routes/` and schemas in `backend/model/`.
   - Preserve unrelated comments, docstrings, and `specs/` files unless explicitly requested.
   - Before finishing any change, run the verification checks listed in `agents/review.md` (`ruff`, `mypy`, `compileall`, `unittest`, frontend `lint`/`tsc`/`test`/`build` when frontend changes, and relevant eval/Docker checks).
