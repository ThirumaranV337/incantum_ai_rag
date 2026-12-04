# Incantum AI RAG Assistant

Full-stack company Q&A RAG application with a **FastAPI** backend (`backend/`) and a **Next.js** streaming chat UI (`frontend/`). Answers are grounded in the Incantum AI knowledge base stored in ChromaDB and streamed in real time over Server-Sent Events (SSE).

---

## Project Structure

```text
incantum_ai_rag/
├── backend/                  # FastAPI RAG API, ChromaDB, SQLite idempotency, Dockerfile
│   ├── main.py               # App lifespan, CORS, request_id logging, /, /ui, /health
│   ├── database.py           # SQLite SQLModel engine (data/idempotency.db)
│   ├── check_db.py           # SQLite table & connectivity check
│   ├── routes/ask_router.py  # POST /ask/ SSE streaming + Groq ChatOpenAI + idempotency
│   ├── model/                # Pydantic & SQLModel schemas
│   ├── rag_components/       # PDF ingestion & ChromaDB loader (all-mpnet-base-v2)
│   ├── static/               # Lightweight HTML/CSS SSE chat UI served at GET /ui
│   ├── knowledge/            # Source PDF(s)
│   ├── vector_db/            # Persistent ChromaDB collection (incantum_company)
│   ├── tests/test_api.py     # unittest suite (19 tests)
│   ├── Dockerfile
│   └── pyproject.toml
├── frontend/                 # Next.js 16.5.0 (App Router) + Tailwind CSS chat UI
│   ├── src/app/              # Root layout, globals.css, and page.tsx
│   ├── src/components/       # ChatInterface.tsx ('use client')
│   ├── src/lib/chatApi.ts    # /health client & /ask/ SSE ReadableStream parser
│   ├── tests/chatApi.test.ts # node:test unit suite (10 tests)
│   ├── Dockerfile
│   └── package.json
├── docker-compose.yml        # Combined backend + frontend container orchestration
├── specs/                    # API and frontend specifications
├── agents/                   # Agent & review guidelines
├── docs/                     # Reference PDFs and review PDFs
└── Review/                   # Verification reports (review1.md - review3.md)
```

---

## Environment Configuration

### Backend (`backend/.env`)
Create `backend/.env` with:

```env
GROQ_API=your_groq_api_key
DATABASE_URL=sqlite:///data/idempotency.db
```

Optional overrides:
- `GROQ_BASE_URL` — defaults to `https://api.groq.com/openai/v1` (model: `openai/gpt-oss-120b`)
- `ALLOWED_ORIGINS` — comma-separated origins for CORS (defaults to allowing `http://localhost:*` and `http://127.0.0.1:*`)

### Frontend (`frontend/.env.local`, optional)
```env
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000
```
*(Defaults to `http://127.0.0.1:8000` if unset.)*

---

## Run Locally (Without Docker)

### 1. Start the Backend (`http://127.0.0.1:8000`)
```bat
cd /d "C:\Users\Thirumaran V\incantum_ai_rag\backend"
uv sync
uv run uvicorn main:app --reload
```

### 2. Start the Frontend (`http://localhost:3000`)
In a second terminal:
```bat
cd /d "C:\Users\Thirumaran V\incantum_ai_rag\frontend"
npm install
npm run dev
```

Open `http://localhost:3000` in your browser (or `http://127.0.0.1:8000/ui` for the built-in static HTML UI and `http://127.0.0.1:8000/docs` for Swagger UI).

---

## Run with Docker Compose

Build and start both containers (`backend` on port `8000`, `frontend` on port `3000`) from the repository root:

```bat
cd /d "C:\Users\Thirumaran V\incantum_ai_rag"
docker compose up --build
```

- Frontend UI: `http://127.0.0.1:3000`
- Backend Health: `http://127.0.0.1:8000/health`
- Stop containers: `docker compose down`

*(SQLite data inside the backend container is persisted in the `backend_data` Docker volume at `/app/data`.)*

---

## API Endpoints

- `GET /` — Returns `{"message": "Incantum AI RAG API is running"}`.
- `GET /ui` — Serves the built-in HTML/CSS streaming chat page.
- `GET /health` — Returns `{ status, request_id, vectorstore_ready, collection, vector_count }` (`503` if ChromaDB is unavailable).
- `POST /ask/?question=<text>` — Retrieves top-4 chunks from `incantum_company` and streams Groq responses as `text/event-stream` SSE events (`token`, `done`, `error`). Supports the `Idempotency-Key` header (5-minute SQLite cache, `409` on conflict/in-flight duplicate, key release on failure for safe retry) and returns `X-Request-ID`.

---

## Running Tests & Checks

### Backend (`backend/`)
```bat
cd /d "C:\Users\Thirumaran V\incantum_ai_rag\backend"
uv run python check_db.py
uv run python -m compileall main.py routes model rag_components logger exception tests
uv run python -m unittest discover -s tests -v
```

### Frontend (`frontend/`)
```bat
cd /d "C:\Users\Thirumaran V\incantum_ai_rag\frontend"
npm test
npx tsc --noEmit
npm run lint
npm run build
```
