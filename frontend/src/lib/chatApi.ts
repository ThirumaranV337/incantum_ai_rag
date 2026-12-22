export type HealthState =
  | { status: "loading"; label: string }
  | { status: "ok"; label: string }
  | { status: "error"; label: string };

export interface HealthApiResponse {
  status?: string;
  request_id?: string;
  vectorstore_ready?: boolean;
  collection?: string;
  vector_count?: number;
  detail?: string;
}

export interface SourceChunk {
  rank: number;
  file_name: string;
  file_type?: string;
  title?: string | null;
  page?: number | null;
  total_pages?: number | null;
  section?: string | null;
  snippet: string;
}

export interface SourceDocumentSummary {
  file_name: string;
  file_type: string;
  title?: string | null;
  total_pages?: number | null;
  chunk_count: number;
  pages_indexed: number[];
}

export interface SourcesListResponse {
  request_id: string;
  collection: string;
  total_sources: number;
  total_chunks: number;
  sources: SourceDocumentSummary[];
}

export interface AgentRunMeta {
  mode?: string;
  tools_used?: string[];
  tokens_used?: number;
  model_calls?: number;
  tool_calls?: number;
}

export interface ParsedSseFrame {
  event: string;
  data: {
    request_id?: string;
    content?: string;
    detail?: string;
    status_code?: number;
    sources?: SourceChunk[];
    mode?: string;
    tools_used?: string[];
    tokens_used?: number;
    model_calls?: number;
    tool_calls?: number;
  };
}

export type FeedbackVote = "up" | "down";

export interface FeedbackResponse {
  request_id: string;
  vote: FeedbackVote;
  sampled: boolean;
  status: string;
}

export interface StreamAskOptions {
  baseUrl?: string;
  question: string;
  agentic?: boolean;
  idempotencyKey: string;
  apiKey?: string;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
  onSources?: (sources: SourceChunk[]) => void;
  onToken: (content: string) => void;
  onDone: (requestId?: string, meta?: AgentRunMeta) => void;
  onError: (detail: string, requestId?: string) => void;
}

export const DEFAULT_API_BASE_URL = "http://127.0.0.1:8000";

export function getApiBaseUrl(envBaseUrl?: string): string {
  const candidate =
    envBaseUrl !== undefined
      ? envBaseUrl
      : typeof process !== "undefined"
      ? process.env.NEXT_PUBLIC_API_BASE_URL
      : undefined;
  const trimmed = candidate?.trim().replace(/\/+$/, "");
  return trimmed || DEFAULT_API_BASE_URL;
}

export function createId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `id-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export function parseSseFrame(rawFrame: string): ParsedSseFrame | null {
  let eventName = "message";
  const dataLines: string[] = [];

  for (const line of rawFrame.split("\n")) {
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trim());
    }
  }

  if (dataLines.length === 0) {
    return null;
  }

  return {
    event: eventName,
    data: JSON.parse(dataLines.join("\n")) as ParsedSseFrame["data"],
  };
}

export async function fetchHealthStatus(
  baseUrl: string = getApiBaseUrl(),
  fetchImpl: typeof fetch = fetch
): Promise<HealthState> {
  try {
    const res = await fetchImpl(`${baseUrl}/health`);
    const data = (await res.json()) as HealthApiResponse;
    if (!res.ok) {
      return {
        status: "error",
        label: data?.detail || `Unavailable (${res.status})`,
      };
    }
    const collection = data.collection || "incantum_company";
    const count = data.vector_count ?? 0;
    return {
      status: "ok",
      label: `Ready (${collection} · ${count} chunks)`,
    };
  } catch {
    return { status: "error", label: "Backend offline" };
  }
}

export async function fetchSources(
  baseUrl: string = getApiBaseUrl(),
  fetchImpl: typeof fetch = fetch,
  apiKey?: string
): Promise<SourcesListResponse> {
  const headers: Record<string, string> = {};
  const trimmedApiKey = apiKey?.trim();
  if (trimmedApiKey) {
    headers["X-API-Key"] = trimmedApiKey;
  }
  const res = await fetchImpl(`${baseUrl}/sources/`, { headers });
  const data = (await res.json()) as SourcesListResponse & { detail?: string };
  if (!res.ok) {
    throw new Error(data?.detail || `Failed to load sources (${res.status})`);
  }
  return data;
}

export async function streamAskQuestion({
  baseUrl = getApiBaseUrl(),
  question,
  agentic = false,
  idempotencyKey,
  apiKey,
  signal,
  fetchImpl = fetch,
  onSources,
  onToken,
  onDone,
  onError,
}: StreamAskOptions): Promise<void> {
  const searchParams = new URLSearchParams({ question });
  if (agentic) {
    searchParams.set("agentic", "true");
  }
  const query = searchParams.toString();
  const headers: Record<string, string> = {
    "Idempotency-Key": idempotencyKey,
  };
  const trimmedApiKey = apiKey?.trim();
  if (trimmedApiKey) {
    headers["X-API-Key"] = trimmedApiKey;
  }

  const response = await fetchImpl(`${baseUrl}/ask/?${query}`, {
    method: "POST",
    headers,
    signal,
  });

  const headerRequestId = response.headers.get("X-Request-ID") ?? undefined;

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody?.detail) {
        detail = errBody.detail;
      }
    } catch {
      // keep status message
    }
    onError(detail, headerRequestId);
    return;
  }

  if (!response.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let sawTerminalEvent = false;

  const handleFrame = (frame: ParsedSseFrame | null) => {
    if (!frame) return;

    if (frame.event === "sources" && Array.isArray(frame.data.sources)) {
      onSources?.(frame.data.sources);
    } else if (frame.event === "token" && typeof frame.data.content === "string") {
      onToken(frame.data.content);
    } else if (frame.event === "done") {
      sawTerminalEvent = true;
      const meta: AgentRunMeta | undefined =
        frame.data.mode ||
        frame.data.tools_used ||
        frame.data.tokens_used !== undefined ||
        frame.data.model_calls !== undefined ||
        frame.data.tool_calls !== undefined
          ? {
              mode: frame.data.mode,
              tools_used: frame.data.tools_used,
              tokens_used: frame.data.tokens_used,
              model_calls: frame.data.model_calls,
              tool_calls: frame.data.tool_calls,
            }
          : undefined;
      onDone(frame.data.request_id || headerRequestId, meta);
    } else if (frame.event === "error") {
      sawTerminalEvent = true;
      onError(
        frame.data.detail || "LLM streaming failed",
        frame.data.request_id || headerRequestId
      );
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";

    for (const rawFrame of frames) {
      if (rawFrame.trim()) {
        handleFrame(parseSseFrame(rawFrame));
      }
    }
  }

  buffer += decoder.decode().replace(/\r\n/g, "\n");
  if (buffer.trim()) {
    handleFrame(parseSseFrame(buffer));
  }

  if (!sawTerminalEvent) {
    onDone(headerRequestId);
  }
}

export async function submitFeedback({
  baseUrl = getApiBaseUrl(),
  requestId,
  vote,
  comment,
  apiKey,
  fetchImpl = fetch,
}: {
  baseUrl?: string;
  requestId: string;
  vote: FeedbackVote;
  comment?: string;
  apiKey?: string;
  fetchImpl?: typeof fetch;
}): Promise<FeedbackResponse> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  const trimmedApiKey = apiKey?.trim();
  if (trimmedApiKey) {
    headers["X-API-Key"] = trimmedApiKey;
  }
  const res = await fetchImpl(`${baseUrl}/feedback/`, {
    method: "POST",
    headers,
    body: JSON.stringify({ request_id: requestId, vote, comment }),
  });
  const data = (await res.json()) as FeedbackResponse & { detail?: string };
  if (!res.ok) {
    throw new Error(data?.detail || `Feedback failed (${res.status})`);
  }
  return data;
}
