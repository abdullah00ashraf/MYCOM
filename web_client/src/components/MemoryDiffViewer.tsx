'use client';

import React from 'react';
import { History } from 'lucide-react';
import type { DualHorizonState } from '@/types/telemetry';

interface MemoryDiffViewerProps {
  dualHorizon: DualHorizonState | null;
}

export function MemoryDiffViewer({ dualHorizon }: MemoryDiffViewerProps) {
  const tokens = dualHorizon?.speculative_tokens ?? [];
  const stateLabel = dualHorizon?.generation_state ?? 'IDLE';

  return (
    <section className="telemetry-panel p-4 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <History className="h-4 w-4 text-emerald-400" />
          <h2 className="font-mono text-xs uppercase tracking-wider text-zinc-300">
            Dual-Horizon Memory Diff Viewer
          </h2>
        </div>

        <div className="flex items-center gap-2 font-mono text-[11px]">
          <span className="rounded border border-zinc-700 bg-zinc-900 px-2 py-0.5 text-zinc-300">
            Played: {(dualHorizon?.played_audio_ms ?? 0).toFixed(0)} ms
          </span>
          <span
            className={`rounded border px-2 py-0.5 ${
              stateLabel === 'INTERRUPTED'
                ? 'border-rose-500/40 bg-rose-950/50 text-rose-300'
                : stateLabel === 'COMPLETED' || stateLabel === 'RECOVERED'
                  ? 'border-emerald-500/40 bg-emerald-950/50 text-emerald-300'
                  : 'border-amber-500/40 bg-amber-950/50 text-amber-300'
            }`}
          >
            {stateLabel}
          </span>
        </div>
      </div>

      {/* Token chips showing 50% word playback commitment vs rolled-back tail */}
      <div className="min-h-[88px] rounded-lg border border-zinc-800 bg-zinc-950/80 p-3">
        {tokens.length === 0 ? (
          <p className="font-mono text-xs text-zinc-500">
            No active speculative buffer tokens. Send a turn or trigger Push-to-Interrupt.
          </p>
        ) : (
          <div className="flex flex-wrap gap-1.5">
            {tokens.map((tok) => {
              const isRolledBack = stateLabel === 'INTERRUPTED' && !tok.committed;
              return (
                <span
                  key={`${tok.idx}-${tok.word}`}
                  title={`[${tok.start_ms.toFixed(0)}ms - ${tok.end_ms.toFixed(0)}ms]`}
                  className={`inline-flex items-baseline gap-1 rounded px-2 py-1 font-mono text-xs ${
                    tok.committed
                      ? 'border border-emerald-500/40 bg-emerald-950/40 text-emerald-200'
                      : isRolledBack
                        ? 'border border-rose-500/40 bg-rose-950/40 text-rose-300 line-through opacity-80'
                        : 'border border-amber-500/40 bg-amber-950/40 text-amber-200'
                  }`}
                >
                  <span>{tok.word}</span>
                  <span className="text-[9px] text-zinc-400">{Math.round(tok.end_ms)}ms</span>
                </span>
              );
            })}
          </div>
        )}
      </div>

      <div className="space-y-2 font-mono text-xs">
        <div className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-2.5">
          <div className="text-[10px] uppercase text-zinc-500">Committed Transcript in LLM Context</div>
          <div className="mt-1 text-zinc-200">
            {dualHorizon?.committed_transcript_after_rollback || '—'}
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-zinc-400">
          <div>
            Rolled-back tokens:{' '}
            <span className="text-rose-400">
              {dualHorizon?.rolled_back_words.length
                ? dualHorizon.rolled_back_words.join(' ')
                : 'None'}
            </span>
          </div>
          <div>
            6s Recovery Cache:{' '}
            <span className={dualHorizon?.recovery_available ? 'text-emerald-400' : 'text-zinc-500'}>
              {dualHorizon?.recovery_available ? 'READY' : 'EMPTY'}
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}
