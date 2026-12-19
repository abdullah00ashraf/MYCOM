'use client';

import React from 'react';
import { Gauge } from 'lucide-react';
import type { BargeInFlushEvent, LatencyTelemetry } from '@/types/telemetry';

interface LatencyMeterProps {
  latency: LatencyTelemetry | null;
  lastFlush: BargeInFlushEvent | null;
}

interface StageBar {
  label: string;
  valueMs: number;
  budgetMs: number;
}

export function LatencyMeter({ latency, lastFlush }: LatencyMeterProps) {
  const stages: StageBar[] = [
    { label: '1. Media Ingest + VAD', valueMs: latency?.media_ingest_ms ?? 0, budgetMs: 30 },
    { label: '2. Turn Arbitration', valueMs: latency?.arbitration_ms ?? 0, budgetMs: 45 },
    { label: '3. Streaming ASR', valueMs: latency?.streaming_asr_ms ?? 0, budgetMs: 55 },
    { label: '4. Intent DAG Patch', valueMs: latency?.intent_dag_ms ?? 0, budgetMs: 20 },
    { label: '5. LLM TTFT', valueMs: latency?.llm_ttft_ms ?? 0, budgetMs: 95 },
    { label: '6. TTS TTFB (Kokoro)', valueMs: latency?.tts_ttfb_ms ?? 0, budgetMs: 45 },
  ];

  const totalMs = latency?.total_turnaround_ms ?? 0;
  const flushMs = lastFlush?.flush_duration_ms ?? latency?.barge_in_flush_ms ?? 0;

  return (
    <section className="telemetry-panel p-4 space-y-4">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Gauge className="h-4 w-4 text-amber-400" />
          <h2 className="font-mono text-xs uppercase tracking-wider text-zinc-300">
            Pipeline Latency Budget (&lt;= 290 ms)
          </h2>
        </div>
        {latency?.speculative_cache_hit && (
          <span className="rounded border border-emerald-500/40 bg-emerald-950/50 px-2 py-0.5 font-mono text-[11px] text-emerald-300">
            PREFETCH HIT
          </span>
        )}
      </div>

      <div className="grid grid-cols-2 gap-3">
        <div className="rounded-lg border border-zinc-800 bg-zinc-950/80 p-3">
          <div className="font-mono text-[11px] text-zinc-400">E2E Turnaround</div>
          <div
            className={`mt-1 font-mono text-2xl font-bold ${
              totalMs <= 300 ? 'text-emerald-400' : 'text-rose-400'
            }`}
          >
            {totalMs.toFixed(1)} <span className="text-xs font-normal text-zinc-500">ms</span>
          </div>
          <div className="font-mono text-[10px] text-zinc-500">Target &lt;= 300 ms</div>
        </div>

        <div className="rounded-lg border border-zinc-800 bg-zinc-950/80 p-3">
          <div className="font-mono text-[11px] text-zinc-400">Barge-In Flush</div>
          <div
            className={`mt-1 font-mono text-2xl font-bold ${
              flushMs <= 15 ? 'text-emerald-400' : flushMs <= 150 ? 'text-amber-400' : 'text-rose-400'
            }`}
          >
            {flushMs.toFixed(2)} <span className="text-xs font-normal text-zinc-500">ms</span>
          </div>
          <div className="font-mono text-[10px] text-zinc-500">Ring drop &lt;= 15 ms</div>
        </div>
      </div>

      <div className="space-y-2">
        {stages.map((stage) => {
          const pct = Math.min(100, (stage.valueMs / stage.budgetMs) * 100);
          const overBudget = stage.valueMs > stage.budgetMs;
          return (
            <div key={stage.label} className="space-y-1">
              <div className="flex justify-between font-mono text-[11px]">
                <span className="text-zinc-300">{stage.label}</span>
                <span className={overBudget ? 'text-rose-400' : 'text-zinc-400'}>
                  {stage.valueMs.toFixed(2)} / {stage.budgetMs} ms
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                <div
                  className={`h-full transition-all duration-150 ${
                    overBudget ? 'bg-rose-500' : 'bg-emerald-500'
                  }`}
                  style={{ width: `${Math.max(pct, stage.valueMs > 0 ? 4 : 0)}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
