'use client';

import React from 'react';
import { Scissors, Sparkles } from 'lucide-react';
import type { StreamedWord, TranscriptRollbackAppliedEvent } from '@/contracts/protocolV2';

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

export function DuplexTranscript({ turns }: DuplexTranscriptProps) {
  return (
    <section
      aria-label="Live Duplex Transcript"
      className="flex flex-col rounded-2xl border border-zinc-800/80 bg-zinc-950/85 p-4 shadow-lg"
    >
      <div className="mb-3 flex items-center justify-between border-b border-zinc-800/80 pb-2">
        <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-zinc-300">
          <Sparkles className="h-3.5 w-3.5 text-emerald-400" />
          Live Duplex Transcript &amp; Rollback Diff
        </div>
        <span className="font-mono text-[11px] text-zinc-500">{turns.length} turns</span>
      </div>

      {turns.length === 0 ? (
        <p className="py-6 text-center font-mono text-xs text-zinc-500">
          Start a call or trigger a Replay Scenario to watch real-time word commit &amp; rollback diffs.
        </p>
      ) : (
        <div className="max-h-72 space-y-3 overflow-y-auto pr-1">
          {turns.map((turn) => (
            <div
              key={`${turn.turn_id}-${turn.speaker}`}
              data-testid={`transcript-turn-${turn.turn_id}`}
              className={`rounded-xl border px-3.5 py-2.5 text-sm ${
                turn.speaker === 'user'
                  ? 'border-sky-500/30 bg-sky-950/20 text-sky-100'
                  : 'border-zinc-800 bg-zinc-900/70 text-zinc-100'
              }`}
            >
              <div className="mb-1 flex items-center justify-between font-mono text-[10px] uppercase text-zinc-400">
                <span>{turn.speaker === 'user' ? 'Caller' : 'MYCOM Bot'}</span>
                {turn.rollback && (
                  <span
                    data-testid="rollback-pill"
                    className="inline-flex items-center gap-1 rounded-full border border-rose-500/40 bg-rose-950/70 px-2 py-0.5 text-[10px] text-rose-300"
                  >
                    <Scissors className="h-2.5 w-2.5" />
                    INTERRUPTED · {turn.rollback.flush_ms.toFixed(1)}ms flush
                  </span>
                )}
              </div>

              <div className="flex flex-wrap gap-x-1.5 gap-y-0.5 leading-relaxed">
                {turn.words.map((w, idx) => {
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
          ))}
        </div>
      )}
    </section>
  );
}
