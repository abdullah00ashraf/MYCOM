'use client';

import React from 'react';
import { Activity, X } from 'lucide-react';
import type { ServerEnvelope, TelemetryMetricsTickEvent } from '@/contracts/protocolV2';

interface TelemetryDrawerProps {
  open: boolean;
  onClose: () => void;
  latestMetrics: TelemetryMetricsTickEvent | null;
  metricsHistory: TelemetryMetricsTickEvent[];
  eventLog: ServerEnvelope[];
}

function MiniSparkline({ values, color }: { values: number[]; color: string }) {
  if (values.length < 2) {
    return <div className="h-6 font-mono text-[10px] text-zinc-600">—</div>;
  }
  const w = 110;
  const h = 24;
  const maxVal = Math.max(1, ...values);
  const pts = values
    .map((v, idx) => {
      const x = (idx / Math.max(1, values.length - 1)) * w;
      const y = h - (Math.max(0, v) / maxVal) * (h - 4) - 2;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
  return (
    <svg width={w} height={h} className="overflow-visible">
      <polyline fill="none" stroke={color} strokeWidth="1.5" points={pts} />
    </svg>
  );
}

export function TelemetryDrawer({
  open,
  onClose,
  latestMetrics,
  metricsHistory,
  eventLog,
}: TelemetryDrawerProps) {
  if (!open) return null;

  return (
    <section
      aria-label="Engineering Telemetry Drawer"
      className="rounded-2xl border border-zinc-800 bg-zinc-950/95 p-4 shadow-2xl space-y-4"
    >
      <div className="flex items-center justify-between border-b border-zinc-800 pb-2">
        <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-zinc-200">
          <Activity className="h-4 w-4 text-amber-400" />
          Engineering Telemetry Drawer (Protocol v2)
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close Telemetry Drawer"
          className="rounded-lg border border-zinc-800 p-1 text-zinc-400 hover:bg-zinc-900 hover:text-zinc-100"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6 font-mono text-xs">
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-2.5">
          <div className="text-[10px] text-zinc-500">VAD Prob</div>
          <div className="text-zinc-100">{(latestMetrics?.vad_prob ?? 0).toFixed(2)}</div>
          <MiniSparkline values={metricsHistory.map((m) => m.vad_prob)} color="#22d3ee" />
        </div>
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-2.5">
          <div className="text-[10px] text-zinc-500">EOU Score</div>
          <div className="text-zinc-100">{(latestMetrics?.eou_score ?? 0).toFixed(2)}</div>
          <MiniSparkline values={metricsHistory.map((m) => m.eou_score)} color="#fbbf24" />
        </div>
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-2.5">
          <div className="text-[10px] text-zinc-500">Interrupt Score</div>
          <div className="text-zinc-100">{(latestMetrics?.interrupt_score ?? 0).toFixed(2)}</div>
          <MiniSparkline values={metricsHistory.map((m) => m.interrupt_score)} color="#f43f5e" />
        </div>
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-2.5">
          <div className="text-[10px] text-zinc-500">Clause TTFA</div>
          <div className="text-zinc-100">{(latestMetrics?.ttfa_ms ?? 0).toFixed(1)} ms</div>
          <MiniSparkline values={metricsHistory.map((m) => m.ttfa_ms)} color="#34d399" />
        </div>
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-2.5">
          <div className="text-[10px] text-zinc-500">TTS RTF</div>
          <div className="text-zinc-100">{(latestMetrics?.rtf ?? 0).toFixed(2)}x</div>
          <MiniSparkline values={metricsHistory.map((m) => m.rtf)} color="#a78bfa" />
        </div>
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-2.5">
          <div className="text-[10px] text-zinc-500">Ring Fill / ICE</div>
          <div className="text-zinc-100">{(latestMetrics?.ring_buffer_fill_ms ?? 0).toFixed(0)} ms</div>
          <div className="mt-1 text-[10px] text-emerald-400">{latestMetrics?.ice_state ?? 'local_ws'}</div>
        </div>
      </div>

      <div>
        <div className="mb-1.5 font-mono text-[10px] uppercase text-zinc-500">
          Protocol v2 Envelope Inspector (latest {eventLog.length})
        </div>
        <div className="max-h-40 overflow-y-auto rounded-xl border border-zinc-800 bg-black/70 p-2.5 font-mono text-[11px] space-y-1">
          {eventLog.slice(-15).reverse().map((ev, idx) => (
            <div key={idx} className="truncate text-zinc-300">
              <span className="text-amber-400">{ev.event_type}</span>{' '}
              <span className="text-zinc-500">{JSON.stringify(ev)}</span>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
