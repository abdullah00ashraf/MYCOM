'use client';

import React, { useState } from 'react';
import { Check, Copy, Scissors, Sparkles } from 'lucide-react';
import type { StreamedWord, TranscriptRollbackAppliedEvent } from '@/contracts/protocolV2';
import { SpotlightSurface } from '@/components/SpotlightSurface';

export interface TranscriptTurnView {
  turn_id: string;
  speaker: 'user' | 'bot';
  words: StreamedWord[];
  is_final: boolean;
  rollback?: TranscriptRollbackAppliedEvent;
}

interface DuplexTranscriptProps {
  turns: TranscriptTurnView[];
}

function CodeBlockCard({ rawFence }: { rawFence: string }) {
  const [copied, setCopied] = useState(false);
  const langMatch = rawFence.match(/^```([a-zA-Z0-9_-]+)?\n?/);
  const lang = langMatch?.[1] || 'code';
  const body = rawFence.replace(/^```[a-zA-Z0-9_-]*\n?/, '').replace(/\n?```$/, '');

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(body);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard API unavailable in restricted contexts
    }
  };

  return (
    <div className="my-1.5 w-full overflow-hidden rounded-xl border border-white/10 bg-[#050608]">
      <div className="flex items-center justify-between border-b border-white/[0.07] bg-zinc-900/70 px-3 py-1 font-mono text-[10px] text-zinc-400">
        <span className="uppercase tracking-wider">{lang}</span>
        <button
          type="button"
          onClick={() => void handleCopy()}
          aria-label="Copy code snippet"
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-zinc-300 hover:bg-zinc-800 hover:text-white"
        >
          {copied ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>
      <pre
        data-testid="code-block"
        className="mycom-scroll overflow-x-auto p-3 font-mono text-xs leading-relaxed text-emerald-300"
      >
        <code>{body}</code>
      </pre>
    </div>
  );
}

export function DuplexTranscript({ turns }: DuplexTranscriptProps) {
  const countLabel = `${turns.length} ${turns.length === 1 ? 'turn' : 'turns'}`;

  return (
    <section aria-label="Live Duplex Transcript" className="flex min-h-0 flex-1 flex-col">
      <SpotlightSurface
        className="flex min-h-0 flex-1 flex-col p-4"
        spotlightColor="rgba(56, 189, 248, 0.06)"
      >
        <div className="relative z-10 mb-3 flex shrink-0 items-center justify-between gap-2 border-b border-white/[0.07] pb-2.5">
          <div className="flex min-w-0 items-center gap-2 font-mono text-[11px] uppercase tracking-wider text-zinc-300">
            <Sparkles className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
            <span className="truncate">Live Duplex Transcript &amp; Rollback Diff</span>
          </div>
          <span className="shrink-0 whitespace-nowrap rounded-full border border-white/[0.08] bg-zinc-900/90 px-2 py-0.5 font-mono text-[10px] text-zinc-400">
            {countLabel}
          </span>
        </div>

        {turns.length === 0 ? (
          <div className="relative z-10 flex flex-1 items-center justify-center py-8 text-center">
            <p className="max-w-md font-mono text-xs leading-relaxed text-zinc-500">
              Start a call or trigger a Replay Scenario to watch real-time word commit, rollback diffs, and code blocks.
            </p>
          </div>
        ) : (
          <div className="mycom-scroll relative z-10 flex-1 space-y-3 overflow-y-auto pr-1 min-h-0 max-h-[340px] lg:max-h-none">
            {turns.map((turn) => {
              const isUser = turn.speaker === 'user';
              return (
                <div
                  key={`${turn.turn_id}-${turn.speaker}`}
                  data-testid={`transcript-turn-${turn.turn_id}`}
                  className={`rounded-xl border px-3.5 py-2.5 text-sm ${
                    isUser
                      ? 'ml-auto max-w-[90%] border-sky-500/25 bg-sky-950/25 text-sky-100'
                      : 'mr-auto max-w-[94%] border-white/[0.07] bg-zinc-900/75 text-zinc-100'
                  }`}
                >
                  <div className="mb-1.5 flex items-center justify-between gap-2 font-mono text-[10px] uppercase text-zinc-400">
                    <span className="inline-flex items-center gap-1.5">
                      {!isUser ? (
                        <>
                          <span
                            aria-hidden="true"
                            className="h-2 w-2 rounded-full bg-gradient-to-tr from-emerald-400 to-cyan-300 shadow-[0_0_8px_rgba(52,211,153,0.75)]"
                          />
                          <span className="text-zinc-300">MYCOM Bot</span>
                        </>
                      ) : (
                        <span className="text-sky-300">Caller</span>
                      )}
                    </span>
                    {turn.rollback && (
                      <span
                        data-testid="rollback-pill"
                        className="inline-flex shrink-0 items-center gap-1 rounded-full border border-rose-500/40 bg-rose-950/75 px-2 py-0.5 text-[10px] text-rose-300"
                      >
                        <Scissors className="h-2.5 w-2.5" />
                        INTERRUPTED · {turn.rollback.flush_ms < 0.05 ? '<0.1' : turn.rollback.flush_ms.toFixed(1)}ms flush
                      </span>
                    )}
                  </div>

                  <div className="flex flex-wrap gap-x-1.5 gap-y-1 leading-relaxed">
                    {turn.words.map((w, idx) => {
                      const trimmed = w.word.trim();
                      if (trimmed.startsWith('```') && trimmed.endsWith('```') && w.status === 'spoken') {
                        return <CodeBlockCard key={`${idx}-code`} rawFence={trimmed} />;
                      }
                      if (w.status === 'rolled_back') {
                        return (
                          <span
                            key={`${idx}-${w.word}`}
                            data-testid="rolled-back-word"
                            title={`Dropped tail (${w.start_ms.toFixed(0)}ms-${w.end_ms.toFixed(0)}ms)`}
                            className="text-rose-400/75 line-through decoration-rose-500/80"
                          >
                            {w.word}
                          </span>
                        );
                      }
                      if (w.status === 'speculative') {
                        return (
                          <span
                            key={`${idx}-${w.word}`}
                            data-testid="speculative-word"
                            className="text-zinc-400/80"
                          >
                            {w.word}
                          </span>
                        );
                      }
                      return (
                        <span key={`${idx}-${w.word}`} data-testid="spoken-word" className="text-white">
                          {w.word}
                        </span>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </SpotlightSurface>
    </section>
  );
}
