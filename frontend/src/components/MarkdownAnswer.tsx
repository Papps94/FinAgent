import ReactMarkdown from "react-markdown";
import rehypeSanitize from "rehype-sanitize";
import remarkGfm from "remark-gfm";

import type { AnswerSource } from "../types";

interface MarkdownAnswerProps {
  answer: string;
  turnId: string;
  onCitationClick: (sourceId: string) => void;
  sources?: AnswerSource[];
}

function linkCitations(answer: string, turnId: string, sources?: AnswerSource[]) {
  const known = sources ? new Set(sources.map((source) => source.source_id)) : null;
  return answer.replace(
    /\[(S\d+)\]/g,
    (match, sourceId: string) => known && !known.has(sourceId)
      ? match
      : `[${sourceId}](#source-${turnId}-${sourceId})`,
  );
}

export function MarkdownAnswer({ answer, turnId, onCitationClick, sources }: MarkdownAnswerProps) {
  const sourceById = new Map(sources?.map((source) => [source.source_id, source]));
  return (
    <div className="assistant-answer min-w-0 break-words text-[15px] leading-7 text-slate-700 sm:text-base sm:leading-7">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[rehypeSanitize]}
        skipHtml
        components={{
          h1: ({ children }) => (
            <h1 className="mb-3 mt-5 text-2xl font-semibold tracking-tight text-ink-950 first:mt-0">
              {children}
            </h1>
          ),
          h2: ({ children }) => (
            <h2 className="mb-2 mt-5 text-xl font-semibold tracking-tight text-ink-950 first:mt-0">
              {children}
            </h2>
          ),
          h3: ({ children }) => (
            <h3 className="mb-2 mt-4 text-base font-semibold text-ink-950 first:mt-0">{children}</h3>
          ),
          p: ({ children }) => <p className="my-3 first:mt-0 last:mb-0">{children}</p>,
          strong: ({ children }) => <strong className="font-semibold text-ink-950">{children}</strong>,
          ul: ({ children }) => <ul className="my-3 list-disc space-y-1 pl-6">{children}</ul>,
          ol: ({ children }) => <ol className="my-3 list-decimal space-y-1 pl-6">{children}</ol>,
          blockquote: ({ children }) => (
            <blockquote className="my-4 border-l-2 border-mint-500 pl-4 text-slate-600">{children}</blockquote>
          ),
          table: ({ children }) => (
            <div className="my-5 max-w-full overflow-x-auto rounded-xl border border-slate-200 bg-white shadow-sm" role="region" aria-label="Financial comparison table" tabIndex={0}>
              <table className="min-w-[560px] w-full border-collapse text-left text-sm tabular-nums">{children}</table>
            </div>
          ),
          th: ({ children }) => (
            <th className="border-b border-slate-200 bg-slate-50 px-4 py-3 font-semibold text-ink-950">
              {children}
            </th>
          ),
          td: ({ children }) => <td className="border-b border-slate-100 px-4 py-3 align-top">{children}</td>,
          pre: ({ children }) => <pre className="my-4 overflow-x-auto rounded-xl bg-ink-950 p-4 text-xs text-slate-100">{children}</pre>,
          code: ({ children }) => (
            <code className="rounded bg-slate-100 px-1.5 py-0.5 text-[0.9em] text-ink-900">{children}</code>
          ),
          a: ({ href, children }) => {
            const match = href?.match(new RegExp(`^#source-${turnId}-(S\\d+)$`));
            if (match) {
              return (
                <a
                  href={href}
                  onClick={(event) => {
                    event.preventDefault();
                    onCitationClick(match[1]);
                  }}
                  title={sourceById.get(match[1])
                    ? `${sourceById.get(match[1])!.company} · ${sourceById.get(match[1])!.reporting_year} · ${sourceById.get(match[1])!.source_filename}`
                    : undefined}
                  className="mx-0.5 inline-flex translate-y-[-1px] items-center rounded-md border border-emerald-100 bg-emerald-50 px-1.5 py-0.5 text-[11px] font-bold text-mint-700 transition hover:border-mint-400 hover:bg-emerald-100 focus:outline-none focus:ring-2 focus:ring-mint-500"
                >
                  {children}
                </a>
              );
            }
            return (
              <a
                href={href}
                target="_blank"
                rel="noreferrer noopener"
                className="font-medium text-mint-600 underline underline-offset-2"
              >
                {children}
              </a>
            );
          },
        }}
      >
        {linkCitations(answer, turnId, sources)}
      </ReactMarkdown>
    </div>
  );
}
