import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  DEFAULT_API_BASE_URL,
  createId,
  fetchHealthStatus,
  fetchSources,
  getApiBaseUrl,
  parseSseFrame,
  streamAskQuestion,
  submitFeedback,
  type AgentRunMeta,
  type SourceChunk,
} from "../src/lib/chatApi.ts";

function makeSseResponse(
  chunks: string[],
  headers: Record<string, string> = {}
): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    },
  });

  return new Response(stream, {
    status: 200,
    headers: {
      "Content-Type": "text/event-stream",
      ...headers,
    },
  });
}

describe("chatApi helpers", () => {
  it("normalizes API base URL and falls back to default", () => {
    assert.equal(getApiBaseUrl(undefined), DEFAULT_API_BASE_URL);
    assert.equal(getApiBaseUrl("   "), DEFAULT_API_BASE_URL);
    assert.equal(
      getApiBaseUrl("http://localhost:8000///"),
      "http://localhost:8000"
    );
  });

  it("generates unique idempotency keys", () => {
    const first = createId();
    const second = createId();
    assert.ok(first.length > 0);
    assert.notEqual(first, second);
  });

  it("parses SSE token, done, error, and empty frames", () => {
    assert.equal(parseSseFrame(": keep-alive"), null);

    const tokenFrame = parseSseFrame(
      'event: token\ndata: {"request_id":"r1","content":"Hello"}'
    );
    assert.deepEqual(tokenFrame, {
      event: "token",
      data: { request_id: "r1", content: "Hello" },
    });

    const doneFrame = parseSseFrame(
      'event: done\ndata: {"request_id":"r1","status_code":200}'
    );
    assert.deepEqual(doneFrame, {
      event: "done",
      data: { request_id: "r1", status_code: 200 },
    });

    const errorFrame = parseSseFrame(
      'event: error\ndata: {"request_id":"r1","detail":"LLM streaming failed","status_code":500}'
    );
    assert.deepEqual(errorFrame, {
      event: "error",
      data: {
        request_id: "r1",
        detail: "LLM streaming failed",
        status_code: 500,
      },
    });

    const sourcesFrame = parseSseFrame(
      'event: sources\ndata: {"request_id":"r1","sources":[{"rank":1,"file_name":"doc.pdf","page":2,"snippet":"excerpt"}]}'
    );
    assert.deepEqual(sourcesFrame, {
      event: "sources",
      data: {
        request_id: "r1",
        sources: [{ rank: 1, file_name: "doc.pdf", page: 2, snippet: "excerpt" }],
      },
    });
  });
});

describe("fetchSources", () => {
  it("loads indexed source documents from /sources/", async () => {
    const fakeFetch: typeof fetch = async (input, init) => {
      assert.equal(input, "http://127.0.0.1:8000/sources/");
      assert.deepEqual(init?.headers, { "X-API-Key": "secret-app-key" });
      return new Response(
        JSON.stringify({
          request_id: "req-src",
          collection: "incantum_company",
          total_sources: 1,
          total_chunks: 134,
          sources: [
            {
              file_name: "Incantum_AI_Synthetic_RAG_Dataset.pdf",
              file_type: "pdf",
              total_pages: 30,
              chunk_count: 134,
              pages_indexed: [1, 2],
            },
          ],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    };

    const result = await fetchSources("http://127.0.0.1:8000", fakeFetch, "secret-app-key");
    assert.equal(result.total_sources, 1);
    assert.equal(result.total_chunks, 134);
    assert.equal(
      result.sources[0].file_name,
      "Incantum_AI_Synthetic_RAG_Dataset.pdf"
    );
  });
});

describe("fetchHealthStatus", () => {
  it("returns collection and chunk count when backend is healthy", async () => {
    const fakeFetch: typeof fetch = async (input) => {
      assert.equal(input, "http://127.0.0.1:8000/health");
      return new Response(
        JSON.stringify({
          status: "ok",
          request_id: "req-1",
          vectorstore_ready: true,
          collection: "incantum_company",
          vector_count: 134,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    };

    const result = await fetchHealthStatus("http://127.0.0.1:8000", fakeFetch);
    assert.deepEqual(result, {
      status: "ok",
      label: "Ready (incantum_company · 134 chunks)",
    });
  });

  it("surfaces 503 detail when vectorstore is unavailable", async () => {
    const fakeFetch: typeof fetch = async () =>
      new Response(JSON.stringify({ detail: "Vectorstore not initialized" }), {
        status: 503,
        headers: { "Content-Type": "application/json" },
      });

    const result = await fetchHealthStatus("http://127.0.0.1:8000", fakeFetch);
    assert.deepEqual(result, {
      status: "error",
      label: "Vectorstore not initialized",
    });
  });

  it("returns Backend offline when fetch throws", async () => {
    const fakeFetch: typeof fetch = async () => {
      throw new Error("ECONNREFUSED");
    };

    const result = await fetchHealthStatus("http://127.0.0.1:8000", fakeFetch);
    assert.deepEqual(result, {
      status: "error",
      label: "Backend offline",
    });
  });
});

describe("streamAskQuestion", () => {
  it("streams chunked SSE frames split across boundaries and sends Idempotency-Key", async () => {
    const tokens: string[] = [];
    let receivedSources: SourceChunk[] = [];
    let doneRequestId: string | undefined;
    let errorDetail: string | undefined;

    const fakeFetch: typeof fetch = async (input, init) => {
      assert.equal(
        input,
        "http://127.0.0.1:8000/ask/?question=What+is+Incantum+AI%3F"
      );
      assert.equal(init?.method, "POST");
      assert.deepEqual(init?.headers, { "Idempotency-Key": "idem-123" });

      return makeSseResponse(
        [
          'event: sources\r\ndata: {"request_id":"req-42","sources":[{"rank":1,"file_name":"Incantum_AI_Synthetic_RAG_Dataset.pdf","page":1,"snippet":"Incantum AI builds enterprise software."}]}\r\n\r\n',
          'event: token\r\ndata: {"request_id":"req-42",',
          '"content":"Incantum "}\r\n\r\nevent: token\ndata: {"request_id":"req-42","content":"AI."}\n\n',
          'event: done\ndata: {"request_id":"req-42","status_code":200}\n\n',
        ],
        { "X-Request-ID": "req-42" }
      );
    };

    await streamAskQuestion({
      baseUrl: "http://127.0.0.1:8000",
      question: "What is Incantum AI?",
      idempotencyKey: "idem-123",
      fetchImpl: fakeFetch,
      onSources: (sources) => {
        receivedSources = sources;
      },
      onToken: (content) => tokens.push(content),
      onDone: (requestId) => {
        doneRequestId = requestId;
      },
      onError: (detail) => {
        errorDetail = detail;
      },
    });

    assert.equal(receivedSources.length, 1);
    assert.equal(receivedSources[0].file_name, "Incantum_AI_Synthetic_RAG_Dataset.pdf");
    assert.deepEqual(tokens, ["Incantum ", "AI."]);
    assert.equal(doneRequestId, "req-42");
    assert.equal(errorDetail, undefined);
  });

  it("includes X-API-Key header when apiKey is provided", async () => {
    let seenHeaders: unknown;
    const fakeFetch: typeof fetch = async (_input, init) => {
      seenHeaders = init?.headers;
      return makeSseResponse(['event: done\ndata: {"request_id":"req-auth","status_code":200}\n\n']);
    };

    await streamAskQuestion({
      baseUrl: "http://127.0.0.1:8000",
      question: "What is Incantum AI?",
      idempotencyKey: "idem-auth",
      apiKey: "  secret-client-key  ",
      fetchImpl: fakeFetch,
      onToken: () => {},
      onDone: () => {},
      onError: () => {},
    });

    assert.deepEqual(seenHeaders, {
      "Idempotency-Key": "idem-auth",
      "X-API-Key": "secret-client-key",
    });
  });

  it("handles HTTP 409 idempotency conflict and preserves X-Request-ID", async () => {
    let errorDetail: string | undefined;
    let errorRequestId: string | undefined;
    let doneCalled = false;

    const fakeFetch: typeof fetch = async () =>
      new Response(
        JSON.stringify({
          detail: "Idempotency-Key already used with a different question",
        }),
        {
          status: 409,
          headers: {
            "Content-Type": "application/json",
            "X-Request-ID": "req-409",
          },
        }
      );

    await streamAskQuestion({
      baseUrl: "http://127.0.0.1:8000",
      question: "Different question",
      idempotencyKey: "idem-dup",
      fetchImpl: fakeFetch,
      onToken: () => {},
      onDone: () => {
        doneCalled = true;
      },
      onError: (detail, requestId) => {
        errorDetail = detail;
        errorRequestId = requestId;
      },
    });

    assert.equal(doneCalled, false);
    assert.equal(
      errorDetail,
      "Idempotency-Key already used with a different question"
    );
    assert.equal(errorRequestId, "req-409");
  });

  it("surfaces SSE error events mid-stream", async () => {
    const tokens: string[] = [];
    let errorDetail: string | undefined;
    let errorRequestId: string | undefined;
    let doneCalled = false;

    const fakeFetch: typeof fetch = async () =>
      makeSseResponse(
        [
          'event: token\ndata: {"request_id":"req-err","content":"Partial "}\n\n',
          'event: error\ndata: {"request_id":"req-err","detail":"LLM streaming failed","status_code":500}\n\n',
        ],
        { "X-Request-ID": "req-err" }
      );

    await streamAskQuestion({
      baseUrl: "http://127.0.0.1:8000",
      question: "What is Incantum AI?",
      idempotencyKey: "idem-err",
      fetchImpl: fakeFetch,
      onToken: (content) => tokens.push(content),
      onDone: () => {
        doneCalled = true;
      },
      onError: (detail, requestId) => {
        errorDetail = detail;
        errorRequestId = requestId;
      },
    });

    assert.deepEqual(tokens, ["Partial "]);
    assert.equal(doneCalled, false);
    assert.equal(errorDetail, "LLM streaming failed");
    assert.equal(errorRequestId, "req-err");
  });

  it("propagates AbortError when stream is cancelled", async () => {
    const controller = new AbortController();
    const fakeFetch: typeof fetch = async (_input, init) => {
      assert.equal(init?.signal, controller.signal);
      controller.abort();
      const err = new Error("Aborted");
      err.name = "AbortError";
      throw err;
    };

    await assert.rejects(
      streamAskQuestion({
        baseUrl: "http://127.0.0.1:8000",
        question: "What is Incantum AI?",
        idempotencyKey: "idem-abort",
        signal: controller.signal,
        fetchImpl: fakeFetch,
        onToken: () => {},
        onDone: () => {},
        onError: () => {},
      }),
      { name: "AbortError" }
    );
  });
});

describe("submitFeedback", () => {
  it("posts thumbs up/down feedback to /feedback/ and handles errors", async () => {
    const fakeOk: typeof fetch = async (input, init) => {
      assert.equal(input, "http://127.0.0.1:8000/feedback/");
      assert.equal(init?.method, "POST");
      assert.deepEqual(init?.headers, {
        "Content-Type": "application/json",
        "X-API-Key": "secret-app-key",
      });
      assert.deepEqual(JSON.parse(String(init?.body)), {
        request_id: "req-99",
        vote: "down",
        comment: "Missing details",
      });
      return new Response(
        JSON.stringify({
          request_id: "req-99",
          vote: "down",
          sampled: true,
          status: "recorded",
        }),
        { status: 201, headers: { "Content-Type": "application/json" } }
      );
    };

    const res = await submitFeedback({
      baseUrl: "http://127.0.0.1:8000",
      requestId: "req-99",
      vote: "down",
      comment: "Missing details",
      apiKey: "secret-app-key",
      fetchImpl: fakeOk,
    });
    assert.equal(res.sampled, true);
    assert.equal(res.vote, "down");

    const fakeErr: typeof fetch = async () =>
      new Response(JSON.stringify({ detail: "Invalid request" }), {
        status: 422,
        headers: { "Content-Type": "application/json" },
      });

    await assert.rejects(
      submitFeedback({
        baseUrl: "http://127.0.0.1:8000",
        requestId: "req-99",
        vote: "up",
        fetchImpl: fakeErr,
      }),
      { message: "Invalid request" }
    );
  });

  it("sends agentic=true when enabled and forwards AgentRunMeta on done", async () => {
    const tokens: string[] = [];
    let receivedMeta: AgentRunMeta | undefined;
    let doneRequestId: string | undefined;

    const fakeFetch: typeof fetch = async (input) => {
      assert.equal(
        input,
        "http://127.0.0.1:8000/ask/?question=What+products%3F&agentic=true"
      );
      return makeSseResponse([
        'event: sources\ndata: {"request_id":"ag-1","sources":[{"rank":1,"file_name":"doc.pdf","page":2,"snippet":"Lens"}]}\n\n',
        'event: token\ndata: {"request_id":"ag-1","content":"Incantum AI offers Lens."}\n\n',
        'event: done\ndata: {"request_id":"ag-1","status_code":200,"mode":"agentic","tools_used":["search_docs","get_document"],"tokens_used":360,"model_calls":2,"tool_calls":2}\n\n',
      ]);
    };

    await streamAskQuestion({
      baseUrl: "http://127.0.0.1:8000",
      question: "What products?",
      agentic: true,
      idempotencyKey: "idem-ag-1",
      fetchImpl: fakeFetch,
      onToken: (t) => tokens.push(t),
      onDone: (rid, meta) => {
        doneRequestId = rid;
        receivedMeta = meta;
      },
      onError: () => assert.fail("Unexpected error"),
    });

    assert.deepEqual(tokens, ["Incantum AI offers Lens."]);
    assert.equal(doneRequestId, "ag-1");
    assert.deepEqual(receivedMeta, {
      mode: "agentic",
      tools_used: ["search_docs", "get_document"],
      tokens_used: 360,
      model_calls: 2,
      tool_calls: 2,
    });
  });
});
