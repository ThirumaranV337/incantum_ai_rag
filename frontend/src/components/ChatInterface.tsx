"use client";

import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";
import SourcesPanel from "@/components/SourcesPanel";
import {
  createId,
  fetchHealthStatus,
  getApiBaseUrl,
  streamAskQuestion,
  submitFeedback,
  type AgentRunMeta,
  type FeedbackVote,
  type HealthState,
  type SourceChunk,
} from "@/lib/chatApi";

type MessageRole = "user" | "assistant";

interface ChatMessage {
  id: string;
  role: MessageRole;
  content: string;
  sources?: SourceChunk[];
  agentMeta?: AgentRunMeta;
  requestId?: string;
  feedback?: FeedbackVote;
  feedbackPending?: boolean;
  retryQuestion?: string;
  retryAgentic?: boolean;
  idempotencyKey?: string;
  isStreaming?: boolean;
  isError?: boolean;
}

const API_BASE_URL = getApiBaseUrl();

const SAMPLE_QUESTIONS = [
  "What is Incantum AI?",
  "What products or services does Incantum AI offer?",
  "Who leads Incantum AI?",
];

export default function ChatInterface() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [agenticRag, setAgenticRag] = useState(true);
  const [isStreaming, setIsStreaming] = useState(false);
  const [selectedSourcesMsgId, setSelectedSourcesMsgId] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthState>({
    status: "loading",
    label: "Checking...",
  });

  const abortControllerRef = useRef<AbortController | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    let active = true;
    void fetchHealthStatus(API_BASE_URL).then((next) => {
      if (active) {
        setHealth(next);
      }
    });
    return () => {
      active = false;
    };
  }, []);

  async function handleRefreshHealth() {
    setHealth({ status: "loading", label: "Checking..." });
    setHealth(await fetchHealthStatus(API_BASE_URL));
  }

  async function handleFeedback(msgId: string, requestId: string, vote: FeedbackVote) {
    updateMessage(msgId, (msg) => ({ ...msg, feedbackPending: true }));
    try {
      await submitFeedback({ baseUrl: API_BASE_URL, requestId, vote, apiKey });
      updateMessage(msgId, (msg) => ({ ...msg, feedback: vote, feedbackPending: false }));
    } catch {
      updateMessage(msgId, (msg) => ({ ...msg, feedbackPending: false }));
    }
  }

  function updateMessage(
    id: string,
    updater: (msg: ChatMessage) => ChatMessage
  ) {
    setMessages((prev) => prev.map((m) => (m.id === id ? updater(m) : m)));
  }

  async function streamAnswer(
    assistantId: string,
    question: string,
    idempotencyKey: string,
    useAgentic: boolean
  ) {
    const controller = new AbortController();
    abortControllerRef.current = controller;
    setIsStreaming(true);

    try {
      await streamAskQuestion({
        baseUrl: API_BASE_URL,
        question,
        agentic: useAgentic,
        idempotencyKey,
        apiKey,
        signal: controller.signal,
        onSources: (sources) => {
          updateMessage(assistantId, (msg) => ({
            ...msg,
            sources,
          }));
        },
        onToken: (chunk) => {
          updateMessage(assistantId, (msg) => ({
            ...msg,
            content: msg.content + chunk,
          }));
        },
        onDone: (requestId, meta) => {
          updateMessage(assistantId, (msg) => ({
            ...msg,
            content: msg.content || "No answer returned.",
            requestId: requestId ?? msg.requestId,
            agentMeta: meta ?? msg.agentMeta,
            isStreaming: false,
            isError: false,
          }));
        },
        onError: (detail, requestId) => {
          updateMessage(assistantId, (msg) => ({
            ...msg,
            content: msg.content
              ? `${msg.content}\n\n[Error: ${detail}]`
              : detail,
            requestId: requestId ?? msg.requestId,
            isStreaming: false,
            isError: true,
          }));
        },
      });
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        updateMessage(assistantId, (msg) => ({
          ...msg,
          content: msg.content || "(Stopped)",
          isStreaming: false,
          isError: true,
        }));
      } else {
        const message =
          err instanceof Error ? err.message : "Network error";
        updateMessage(assistantId, (msg) => ({
          ...msg,
          content: message,
          isStreaming: false,
          isError: true,
        }));
      }
    } finally {
      updateMessage(assistantId, (msg) => ({
        ...msg,
        isStreaming: false,
      }));
      abortControllerRef.current = null;
      setIsStreaming(false);
      textareaRef.current?.focus();
    }
  }

  async function sendQuestion(rawQuestion: string) {
    const trimmed = rawQuestion.trim();
    if (!trimmed || isStreaming) {
      return;
    }

    const currentAgentic = agenticRag;
    const idempotencyKey = createId();
    const userMsg: ChatMessage = {
      id: createId(),
      role: "user",
      content: trimmed,
    };
    const assistantId = createId();
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      retryQuestion: trimmed,
      retryAgentic: currentAgentic,
      idempotencyKey,
      isStreaming: true,
      isError: false,
    };

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setSelectedSourcesMsgId(null);
    setInput("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }

    await streamAnswer(assistantId, trimmed, idempotencyKey, currentAgentic);
  }

  async function handleRetry(msg: ChatMessage) {
    if (isStreaming || !msg.retryQuestion || !msg.idempotencyKey) {
      return;
    }

    setSelectedSourcesMsgId(null);
    updateMessage(msg.id, (current) => ({
      ...current,
      content: "",
      sources: undefined,
      agentMeta: undefined,
      requestId: undefined,
      isStreaming: true,
      isError: false,
    }));

    await streamAnswer(
      msg.id,
      msg.retryQuestion,
      msg.idempotencyKey,
      msg.retryAgentic ?? agenticRag
    );
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void sendQuestion(input);
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void sendQuestion(input);
    }
  }

  function handleStop() {
    abortControllerRef.current?.abort();
  }

  function handleClear() {
    abortControllerRef.current?.abort();
    setMessages([]);
    setSelectedSourcesMsgId(null);
    textareaRef.current?.focus();
  }

  let latestAssistantMsg: ChatMessage | undefined;
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (messages[i].role === "assistant") {
      latestAssistantMsg = messages[i];
      break;
    }
  }

  const selectedSourcesMsg = selectedSourcesMsgId
    ? messages.find((m) => m.id === selectedSourcesMsgId)
    : undefined;
  const activeSourcesMsg = selectedSourcesMsg ?? latestAssistantMsg;
  const isViewingOlderTurn = Boolean(
    selectedSourcesMsg &&
      latestAssistantMsg &&
      selectedSourcesMsg.id !== latestAssistantMsg.id
  );

  const badgeStyles =
    health.status === "ok"
      ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300"
      : health.status === "error"
      ? "bg-red-100 text-red-800 dark:bg-red-950 dark:text-red-300"
      : "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300";

  return (
    <div className="flex h-dvh w-full justify-center bg-slate-100 p-0 sm:p-4 dark:bg-zinc-950">
      <div className="flex h-full w-full max-w-7xl flex-col gap-4 lg:flex-row">
        <section
          aria-label="Incantum AI Chat"
          className="flex min-h-0 flex-1 flex-col overflow-hidden bg-white shadow-lg sm:rounded-2xl sm:border sm:border-slate-200 dark:bg-zinc-900 dark:sm:border-zinc-800"
        >
        <header className="flex items-center justify-between gap-3 border-b border-slate-200 px-5 py-4 dark:border-zinc-800">
          <div>
            <h1 className="text-lg font-bold tracking-tight text-slate-900 dark:text-zinc-100">
              Incantum AI Assistant
            </h1>
            <p className="text-xs text-slate-500 dark:text-zinc-400">
              {agenticRag
                ? "Agentic RAG (LangChain ChatOpenAI + tools)"
                : "Grounded company Q&A with live SSE streaming"}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setAgenticRag((prev) => !prev)}
              aria-pressed={agenticRag}
              title="Toggle Agentic RAG mode (uses LangChain ChatOpenAI agent with search_docs and get_document tools)"
              className={`rounded-lg border px-2.5 py-1 text-xs font-semibold transition ${
                agenticRag
                  ? "border-blue-600 bg-blue-50 text-blue-700 dark:border-blue-500 dark:bg-blue-950/60 dark:text-blue-300"
                  : "border-slate-200 bg-white text-slate-600 hover:bg-slate-50 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-300"
              }`}
            >
              Agentic RAG: {agenticRag ? "On" : "Off"}
            </button>
            <input
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder="X-API-Key"
              aria-label="API Key"
              autoComplete="off"
              className="w-36 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs text-slate-800 placeholder-slate-400 focus:border-blue-500 focus:bg-white focus:outline-none dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100"
            />
            <button
              type="button"
              onClick={() => void handleRefreshHealth()}
              title="Click to refresh backend health status"
              className={`rounded-full px-2.5 py-1 text-xs font-semibold transition hover:opacity-85 ${badgeStyles}`}
            >
              {health.label}
            </button>
            <button
              type="button"
              onClick={handleClear}
              className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-50 hover:text-slate-900 dark:border-zinc-700 dark:text-zinc-300 dark:hover:bg-zinc-800"
            >
              Clear
            </button>
          </div>
        </header>

        <div className="flex flex-1 flex-col gap-4 overflow-y-auto bg-slate-50 p-5 dark:bg-zinc-950/60">
          {messages.length === 0 ? (
            <div className="my-auto flex flex-col items-center gap-3 text-center">
              <p className="text-sm text-slate-600 dark:text-zinc-400">
                Ask any question about Incantum AI.
              </p>
              <div className="flex flex-wrap justify-center gap-2">
                {SAMPLE_QUESTIONS.map((q) => (
                  <button
                    key={q}
                    type="button"
                    onClick={() => void sendQuestion(q)}
                    className="rounded-full border border-slate-200 bg-white px-3.5 py-1.5 text-xs font-medium text-slate-700 transition hover:border-blue-500 hover:bg-blue-50 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:border-blue-400 dark:hover:bg-zinc-800"
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg) => (
              <div
                key={msg.id}
                className={`flex max-w-[85%] flex-col gap-1 ${
                  msg.role === "user"
                    ? "self-end items-end"
                    : "self-start items-start"
                }`}
              >
                <span className="px-1 text-[11px] font-semibold text-slate-500 dark:text-zinc-400">
                  {msg.role === "user" ? "You" : "Incantum AI"}
                </span>

                <div
                  className={`whitespace-pre-wrap break-words rounded-2xl px-4 py-2.5 text-sm leading-relaxed ${
                    msg.role === "user"
                      ? "rounded-br-sm bg-blue-600 text-white"
                      : msg.isError
                      ? "rounded-bl-sm border border-red-200 bg-red-50 text-red-700 dark:border-red-900/60 dark:bg-red-950/50 dark:text-red-300"
                      : "rounded-bl-sm border border-slate-200 bg-white text-slate-800 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-100"
                  }`}
                >
                  {msg.content}
                  {msg.isStreaming && (
                    <span className="ml-0.5 inline-block animate-pulse">▍</span>
                  )}
                </div>

                {(msg.requestId ||
                  msg.agentMeta ||
                  (msg.sources && msg.sources.length > 0) ||
                  (msg.isError && msg.retryQuestion)) && (
                  <div className="flex flex-wrap items-center gap-2 px-1">
                    {msg.sources && msg.sources.length > 0 && (
                      <button
                        type="button"
                        onClick={() => setSelectedSourcesMsgId(msg.id)}
                        className={`rounded px-1.5 py-0.5 text-[10px] font-medium transition ${
                          activeSourcesMsg?.id === msg.id
                            ? "bg-blue-600 text-white"
                            : "bg-slate-200/80 text-slate-600 hover:bg-blue-100 dark:bg-zinc-800 dark:text-zinc-300 dark:hover:bg-zinc-700"
                        }`}
                      >
                        Sources ({msg.sources.length})
                      </button>
                    )}
                    {msg.agentMeta?.mode === "agentic" && (
                      <span className="rounded bg-blue-50 px-1.5 py-0.5 text-[10px] font-medium text-blue-700 dark:bg-blue-950/60 dark:text-blue-300">
                        Agentic RAG
                        {msg.agentMeta.tools_used && msg.agentMeta.tools_used.length > 0
                          ? ` · ${msg.agentMeta.tools_used.join(", ")}`
                          : ""}
                        {typeof msg.agentMeta.tokens_used === "number"
                          ? ` · ${msg.agentMeta.tokens_used} tokens`
                          : ""}
                      </span>
                    )}
                    {msg.requestId && (
                      <span className="font-mono text-[10px] text-slate-400 dark:text-zinc-500">
                        request_id: {msg.requestId}
                      </span>
                    )}
                    {msg.requestId && !msg.isStreaming && !msg.isError && (
                      <div className="flex items-center gap-1" aria-label="Answer feedback">
                        <button
                          type="button"
                          disabled={msg.feedbackPending}
                          onClick={() => void handleFeedback(msg.id, msg.requestId!, "up")}
                          aria-label="Thumbs up"
                          className={`rounded px-1.5 py-0.5 text-[11px] transition ${
                            msg.feedback === "up"
                              ? "bg-emerald-600 text-white"
                              : "bg-slate-200/80 text-slate-600 hover:bg-emerald-100 dark:bg-zinc-800 dark:text-zinc-300"
                          }`}
                        >
                          👍
                        </button>
                        <button
                          type="button"
                          disabled={msg.feedbackPending}
                          onClick={() => void handleFeedback(msg.id, msg.requestId!, "down")}
                          aria-label="Thumbs down"
                          className={`rounded px-1.5 py-0.5 text-[11px] transition ${
                            msg.feedback === "down"
                              ? "bg-red-600 text-white"
                              : "bg-slate-200/80 text-slate-600 hover:bg-red-100 dark:bg-zinc-800 dark:text-zinc-300"
                          }`}
                        >
                          👎
                        </button>
                      </div>
                    )}
                    {msg.isError && msg.retryQuestion && !isStreaming && (
                      <button
                        type="button"
                        onClick={() => void handleRetry(msg)}
                        className="text-[11px] font-semibold text-blue-600 hover:underline dark:text-blue-400"
                      >
                        Retry
                      </button>
                    )}
                  </div>
                )}
              </div>
            ))
          )}
          <div ref={messagesEndRef} />
        </div>

        <form
          onSubmit={handleSubmit}
          className="border-t border-slate-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900"
        >
          <div className="flex items-end gap-2.5">
            <textarea
              ref={textareaRef}
              rows={1}
              value={input}
              disabled={isStreaming}
              placeholder="Ask a question about Incantum AI..."
              aria-label="Question"
              onChange={(e) => {
                setInput(e.target.value);
                e.target.style.height = "auto";
                e.target.style.height = `${Math.min(e.target.scrollHeight, 140)}px`;
              }}
              onKeyDown={handleKeyDown}
              className="max-h-36 min-h-[44px] flex-1 resize-none rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-sm text-slate-900 placeholder-slate-400 focus:border-blue-500 focus:bg-white focus:outline-none disabled:opacity-60 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100 dark:focus:bg-zinc-900"
            />

            <button
              type="submit"
              disabled={isStreaming || !input.trim()}
              className="rounded-xl bg-blue-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
            >
              Send
            </button>

            {isStreaming && (
              <button
                type="button"
                onClick={handleStop}
                className="rounded-xl border border-red-200 bg-red-50 px-4 py-2.5 text-sm font-semibold text-red-700 transition hover:bg-red-100 dark:border-red-900/60 dark:bg-red-950/60 dark:text-red-300"
              >
                Stop
              </button>
            )}
          </div>
        </form>
      </section>

      <SourcesPanel
        sources={activeSourcesMsg?.sources}
        question={activeSourcesMsg?.retryQuestion}
        isStreaming={activeSourcesMsg?.isStreaming}
        hasAssistantMessage={Boolean(latestAssistantMsg)}
        isViewingOlderTurn={isViewingOlderTurn}
        onSelectLatest={() => setSelectedSourcesMsgId(null)}
      />
      </div>
    </div>
  );
}
