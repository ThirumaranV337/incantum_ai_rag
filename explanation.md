# Day 1 Task Guide (16th December) — Explained Simply

> **Big Idea in One Sentence:**  
> Until now, our RAG chatbot worked like a restaurant with the kitchen door closed — customers got food, and we knew how fast it was only during offline tests, not live. **Today's job is to put a glass window into the kitchen** so for every live user question, we can see each step (**embed -> search -> rerank -> AI answer**), how long each step took, how many tokens it spent, and what it costs.

---

## 1. Where Our App Starts Today vs. Where We Want to Go

Right now in our codebase (`incantum_ai_rag`):
- Our logger (`backend/logger/logger.py`) writes **plain-text lines** into a local file (`logs/...log`) with a `request_id`.
- Our evaluation script (`backend/evaluation/evaluate_rag.py`) measures total retrieval latency, generation latency, and token counts **only when we run offline benchmarks** (`sealed_test`).
- Live requests (`POST /ask/`) do **not** yet break down time per internal step, do **not** send traces to a dashboard, and do **not** have a live latency/cost report or feedback button.

![Before vs Day 1 Goal Flowchart](docs/images/diagram_1_before_after.png)

---

## 2. Block 1 — Theory (90 min) Made Super Simple

### 2.1 Logs vs. Metrics vs. Traces (The Food Delivery Analogy)

Imagine you run a pizza shop and a customer complains: *"My pizza was late!"* You have three ways to investigate:

| Tool | Real-Life Analogy | What It Tells You | Example in Our App |
| :--- | :--- | :--- | :--- |
| **Logs** | **Diary notes** written line-by-line | What happened at one exact moment | `{"request_id": "abc", "stage": "rerank", "duration_ms": 3180, "outcome": "ok"}` |
| **Metrics** | **Car dashboard gauges** (numbers over time) | Overall health & speed trends across *all* users | `p95 generation = 17.3 s`, `error_rate = 0%`, `avg_tokens = 2,293` |
| **Traces** | **Parcel tracking timeline** from start to finish | Every single step (**Span**) for **one specific request** | Request `abc`: `Embed -> Retrieve -> Rerank -> Generate` shown as a waterfall |

![Logs vs Metrics vs Traces Diagram](docs/images/diagram_2_logs_metrics_traces.png)

- **Trace** = the whole story of one question (`request_id`).
- **Span** = one chapter inside that story (`embed`, `retrieve`, `rerank`, `generate`).

---

### 2.2 Langfuse vs. OpenTelemetry (and Why SDK Versions Must Match)

- **OpenTelemetry (OTel):** Think of it like **USB-C**. It is a universal, open standard that works with any app (FastAPI, Python, databases) and lets you send your traces to many dashboards.
- **Langfuse:** Think of it like a **specialist AI doctor's monitor**. On top of timing, it is built specifically for RAG and LLMs — showing the prompt, which PDF chunks were retrieved, token counts, and estimated dollar cost.
- **Why must the SDK version match the server version?**
  - The **SDK** (Python library inside our `backend/`) talks over HTTP to the **Server** (the Langfuse or OTel collector).
  - If your Python code installs SDK `v3` (which expects new `/api/public/otel` or v3 endpoints), but your Docker/local server is running `v2`, they speak different languages — traces fail with `404`/`422` or disappear silently. **Always check server version == SDK version.**
- **What is the 30-minute safety hatch?**
  - If setting up Langfuse or OTel takes longer than **30 minutes** (Docker trouble, port conflict, auth errors), **stop fighting the setup**!
  - Instead, save spans into a simple **SQLite table** (just like `backend/database.py` already saves `IdempotencyRecord` in SQLite!) and add a tiny query page/endpoint (e.g. `GET /traces`) to view them, and write down why you fell back.

---

### 2.3 What Must Be Redacted (Hidden) Before Logging or Sharing Screenshots

Think of redaction like putting black marker over private lines before posting a photo online. **Never leak:**
1. **Secrets & API Keys:** `GROQ_API`, `HF_TOKEN`, `LANGFUSE_SECRET_KEY`, passwords, `DATABASE_URL` credentials.
2. **Auth Headers & Tokens:** `Authorization: Bearer ...`, session cookies.
3. **Personal Info (PII):** User emails, phone numbers, home addresses, private user IDs if sensitive.
4. **Sensitive Document Text / Prompts (when sharing externally):** Full internal PDF paragraphs or raw user questions if the dataset is confidential — store/display redacted placeholders like `[REDACTED]` or truncate safely (just as `source_utils.py` already strips local host file paths!).

---

### 2.4 p50, p95, p99 vs. Average (`mean`) — Why Average Lies!

Imagine 10 customers wait in a coffee shop line:
- **9 customers** wait **1 second** each.
- **1 customer** has a machine jam and waits **101 seconds**.

What is the **Average** wait? `(9 * 1 + 101) / 10 = 11 seconds`.
Notice **nobody** actually waited 11 seconds! Nine people waited 1s, and one waited 101s. The average was pulled upward by one freak outlier — OR in a bigger crowd of 100 people where 95 wait `1s` and 5 wait `20s`, the average looks super fast (`~1.95s`), **hiding the fact that 5% of your users had a terrible `20s` wait**.

Percentiles fix that by sorting everyone's time from fastest to slowest:

```text
Fastest ------------------------------------------------------------> Slowest
[ 1s, 1s, 1s, ... (50th person) ... (95th person) ... (99th person) | 101s ]
                    ^ p50             ^ p95             ^ p99
                 ("Typical")     ("Bad-luck 5%")   ("Worst 1%")
```

- **p50 (Median):** 50% of requests are faster, 50% are slower. Shows the **typical experience**.
- **p95:** 95% of requests finish faster than this number; only the slowest 5% are worse. Shows **realistic worst-case experience without single freak spikes**.
- **p99:** 99% finish faster; catches rare tail disasters.

---

### 2.5 Cost per Query and Cost per 1,000 Queries

AI models charge by **tokens** (~0.75 of an English word):
1. **Prompt (Input) Tokens:** System instructions + the 5 retrieved PDF chunks + the user's question.
2. **Completion (Output) Tokens:** The answer words the AI writes back.

**Simple Math Formula:**
$$\text{Cost per query} = (\text{prompt\_tokens} \times \text{input price}) + (\text{completion\_tokens} \times \text{output price})$$
$$\text{Cost per 1,000 queries} = \text{Cost per query} \times 1{,}000$$

In our real `incantum_ai_rag` setup (from `evaluation/EVALUATION_REPORT.md`):
- **Embeddings (`all-mpnet-base-v2`)** and **Cross-Encoder Reranker (`ms-marco-MiniLM-L-12-v2`)** run locally on CPU -> **`$0.00` API cost**.
- **LLM (`openai/gpt-oss-120b` on Groq):** Across `20` `sealed_test` queries:
  - **v1 (`dense`):** `43,299` input + `3,410` output = `46,709` total tokens -> **`~2,335` tokens/query** (`~2,165` input + `~171` output).
  - **Best v2 (`hybrid_rerank`):** `42,335` input + `3,529` output = `45,864` total tokens -> **`~2,293` tokens/query** (`~2,117` input + `~176` output).
- Notice: Better retrieval actually sent **fewer total tokens** (`-845` tokens across 20 queries)!

---

## 3. Block 2 — Week 3 Mini Brief (20 min)

Think of this as a 1-page note to your team lead explaining:
1. **What ships in v2:**
   - **Combined chunker** (`#`/`##`/`###` Markdown headers + `1000/150` split -> `134` chunks).
   - **Hybrid Search + Cross-Encoder Reranking** (`dense` + `BM25 RRF` taking `30` candidates -> `cross-encoder/ms-marco-MiniLM-L-12-v2` picking top `5`).
   - **Persistent `/app/vector_db` volume** rebuilt cleanly when missing + **GitHub Actions CI** with a 10-question retrieval gate.
2. **Which real numbers prove v2 beats v1 (from our `sealed_test` of 20 unseen questions):**
   - `Recall@5`: `0.8750 -> 0.9583` (`+8.33 pp`)
   - `Recall@10`: `0.9583 -> 1.0000` (`100%`)
   - `Precision@5`: `0.2167 -> 0.2500`
   - `nDCG@5`: `0.8725 -> 0.9236`
   - `Correctness`: `4.70 -> 4.85 / 5`
   - `Groundedness`: `4.65 -> 4.85 / 5`
   - `Total answer tokens`: `46,709 -> 45,864` (`-845` fewer tokens)
3. **What are the risks to watch:**
   - **Reranker speed on CPU:** Added ~`3.16 s` per query (`89.46 ms -> 3253.72 ms` mean retrieval latency).
   - **Groq API latency & rate limits:** Generation takes `~13.2 s` mean (`17.3 s` p95) and hit temporary `502`/rate-limit retries under load.
   - **Multi-page synthesis edge cases:** Questions needing multiple pages (like `sealed-011`) can leave one page ranked `6–10` when `top_k=5`.

---

## 4. Block 3 — Structured JSON Logs to `stdout` (35 min)

### Why JSON instead of Plain Text, and Why `stdout`?
- **Plain text:** `[ 2026-12-10 ] 187 main - INFO - request_id=abc retrieval took 3.2s` -> hard for tools to search by `stage` or compute `p95(duration_ms)`.
- **JSON (`stdout`):** Every event prints one single JSON line to the terminal (`stdout`), which Docker Compose and cloud log viewers automatically read!

For **one user question** (`request_id = "req-901"`), you should see a clean trail like this:

```json
{"ts":"2026-12-16T10:00:01Z","level":"INFO","request_id":"req-901","stage":"embed","duration_ms":42.1,"outcome":"ok"}
{"ts":"2026-12-16T10:00:01Z","level":"INFO","request_id":"req-901","stage":"retrieve","duration_ms":44.0,"candidates":30,"outcome":"ok"}
{"ts":"2026-12-16T10:00:04Z","level":"INFO","request_id":"req-901","stage":"rerank","duration_ms":3167.5,"kept":5,"outcome":"ok"}
{"ts":"2026-12-16T10:00:17Z","level":"INFO","request_id":"req-901","stage":"generate","duration_ms":13190.6,"prompt_tokens":2117,"completion_tokens":176,"outcome":"ok"}
```

If you filter by `request_id == "req-901"`, you instantly see the whole story from start to finish!

---

## 5. Block 4 — Trace the Pipeline (65 min)

Inside `POST /ask/`, one request splits into **4 sequential spans** under a parent `ask` trace:

![Pipeline Spans Waterfall Timeline](docs/images/diagram_3_pipeline_spans.png)

Each span records:
- `trace_id` / `request_id`
- `stage` (`embed`, `retrieve`, `rerank`, `generate`)
- `model` (`all-mpnet-base-v2`, `bm25+chroma`, `ms-marco-MiniLM-L-12-v2`, `openai/gpt-oss-120b`)
- `duration_ms`
- `prompt_tokens`, `completion_tokens`, `total_tokens` (on `generate`)
- `status` (`ok` or `error`)

---

## 6. Block 5 — Latency & Cost Report (30 min)

From our verified `sealed_test` (`20` queries) and `dev` (`50` queries) benchmarks:

| Setup | Retrieval Mean / P95 | Generation Mean / P95 | Slowest Stage | Tokens / Query |
| :--- | :---: | :---: | :--- | :---: |
| **v1 (`dense`, `k=5`)** | `89.46 ms` / `121.55 ms` | `15,814.54 ms` / `19,905.98 ms` | **LLM Generation (Groq API)** | `~2,335` |
| **Best v2 (`hybrid_rerank`, `k=5`)** | `3,253.72 ms` / `3,923.73 ms` | `13,190.64 ms` / `17,309.40 ms` | **LLM Generation (Groq API)** (#2: CPU Rerank) | `~2,293` |

*(Plus remember: on retrieval alone, **Reranking** (`~3.2 s`) is by far the slowest local step compared to dense+BM25 search (`~86 ms`).)*

---

## 7. Quick Answers for Your Daily Log

1. **Where does the time go?**
   - **End-to-end (`POST /ask/`):** Most wall-clock time goes to **LLM Generation (`generate`)** over the external Groq API (`~13.2 s` mean, `~17.3 s` p95 on free-tier quota with backoff), followed by **Cross-Encoder Reranking (`rerank`)** on local CPU (`~3.25 s` mean, `~3.92 s` p95). **Embed + Dense/BM25 retrieval** together take under `~90 ms` (`< 0.1 s`).
2. **Why is `p95` better than the average?**
   - An average hides slow experiences behind fast ones (or gets distorted by one extreme outlier). **`p95` guarantees that 95 out of 100 real users finish within that time**, showing you what the slowest 5% of regular traffic actually feels like.
3. **What must be redacted before sharing a screenshot?**
   - API keys (`GROQ_API`, Langfuse/OTel keys), `Authorization` / auth headers, `.env` secrets, local host filesystem paths (if sensitive), database connection credentials, and any confidential customer/PII text inside user questions, prompts, or retrieved snippets.

---

## 8. "Done" Checklist for Today's Task

- [ ] Write **Week 3 mini brief** (what ships in v2, eval proof numbers, risks).
- [ ] Switch backend logs to **structured JSON to `stdout`** with `request_id`, `stage`, `duration_ms`, and `outcome`.
- [ ] Add **tracing spans** for `embed`, `retrieve`, `rerank`, `generate` (with model & token counts) — via Langfuse/OTel (version-matched), or SQLite `traces` table + small query page if blocked past 30 min.
- [ ] Generate **Latency & Cost Report** (`p50` + `p95` per stage, cost per query & per 1,000 queries, v1 vs best setup, naming the slowest stage).
- [ ] Answer the **3 daily log questions** cleanly.
