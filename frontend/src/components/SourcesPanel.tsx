import type { SourceChunk } from "@/lib/chatApi";

export interface SourcesPanelProps {
  sources?: SourceChunk[];
  question?: string;
  isStreaming?: boolean;
  hasAssistantMessage: boolean;
  isViewingOlderTurn: boolean;
  onSelectLatest: () => void;
}

/** Right-hand sidebar displaying retrieved source chunks outside the chat transcript. */
export default function SourcesPanel({
  sources,
  question,
  isStreaming = false,
  hasAssistantMessage,
  isViewingOlderTurn,
  onSelectLatest,
}: SourcesPanelProps) {
  const sourceCount = sources?.length ?? 0;

  return (
    <aside
      aria-label="Sources"
      className="flex h-64 w-full shrink-0 flex-col overflow-hidden bg-white shadow-lg sm:rounded-2xl sm:border sm:border-slate-200 lg:h-full lg:w-96 xl:w-[26rem] dark:bg-zinc-900 dark:sm:border-zinc-800"
    >
      <header className="flex items-start justify-between gap-2 border-b border-slate-200 px-4 py-4 dark:border-zinc-800">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <h2 className="text-sm font-bold tracking-tight text-slate-900 dark:text-zinc-100">
              Sources
            </h2>
            {sourceCount > 0 && (
              <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-semibold text-slate-700 dark:bg-zinc-800 dark:text-zinc-200">
                {sourceCount}
              </span>
            )}
          </div>
          <p
            className="mt-0.5 truncate text-xs text-slate-500 dark:text-zinc-400"
            title={question}
          >
            {question ? `For: ${question}` : "Retrieved document chunks"}
          </p>
        </div>

        {isViewingOlderTurn && (
          <button
            type="button"
            onClick={onSelectLatest}
            className="shrink-0 rounded-lg border border-slate-200 px-2.5 py-1 text-[11px] font-medium text-blue-600 transition hover:bg-slate-50 dark:border-zinc-700 dark:text-blue-400 dark:hover:bg-zinc-800"
          >
            Latest
          </button>
        )}
      </header>

      <div className="flex flex-1 flex-col gap-2.5 overflow-y-auto bg-slate-50 p-4 dark:bg-zinc-950/60">
        {!hasAssistantMessage ? (
          <p className="my-auto text-center text-xs text-slate-500 dark:text-zinc-400">
            Sources will appear here when an answer cites documents.
          </p>
        ) : isStreaming && !sources ? (
          <p className="my-auto animate-pulse text-center text-xs text-slate-500 dark:text-zinc-400">
            Retrieving sources...
          </p>
        ) : !sources || sources.length === 0 ? (
          <p className="my-auto text-center text-xs text-slate-500 dark:text-zinc-400">
            No sources cited for this response.
          </p>
        ) : (
          <ul className="flex flex-col gap-2.5">
            {sources.map((src) => (
              <li
                key={`panel-src-${src.rank}-${src.file_name}-${src.page ?? "na"}`}
                className="rounded-xl border border-slate-200 bg-white p-3 text-xs text-slate-600 shadow-xs dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300"
              >
                <div className="flex flex-wrap items-center gap-1.5 font-semibold text-slate-800 dark:text-zinc-100">
                  <span>
                    [{src.rank}] {src.file_name}
                  </span>
                  {src.page != null && (
                    <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-700 dark:bg-zinc-800 dark:text-zinc-300">
                      p. {src.page}
                    </span>
                  )}
                </div>
                {src.section && (
                  <p className="mt-1 text-[11px] font-medium text-slate-500 dark:text-zinc-400">
                    {src.section}
                  </p>
                )}
                {src.snippet && (
                  <p className="mt-1.5 text-[11px] leading-relaxed text-slate-600 dark:text-zinc-400">
                    {src.snippet}
                  </p>
                )}
              </li>
            ))}
          </ul>
        )}
      </div>
    </aside>
  );
}
