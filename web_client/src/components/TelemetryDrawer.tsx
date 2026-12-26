'use client';

import React, { useEffect } from 'react';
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
    return <div className="mt-1 h-5 font-mono text-[10px] text-zinc-600">—</div>;
  }
  const w = 110;
  const h = 22;
  const maxVal = Math.max(1, ...values);
  const pts = values
    .map((v, idx) => {
      const x = (idx / Math.max(1, values.length - 1)) * w;
      const y = h - (Math.max(0, v) / maxVal) * (h - 4) - 2;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
  return (
    <svg width={w} height={h} className="mt-1 overflow-visible">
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
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <>
      <div
        aria-hidden="true"
        onClick={onClose}
        className="fixed inset-0 z-30 bg-black/55 backdrop-blur-[2px] lg:hidden"
      />
      <aside
        aria-label="Engineering Telemetry Drawer"
        className="fixed inset-y-0 right-0 z-40 flex w-full max-w-md flex-col border-l border-white/10 bg-[#0A0C12]/95 p-4 shadow-[-20px_0_60px_rgba(0,0,0,0.75)] backdrop-blur-xl"
      >
        <div className="mb-4 flex shrink-0 items-center justify-between border-b border-white/[0.08] pb-3">
          <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-zinc-200">
            <Activity className="h-4 w-4 text-amber-400" />
            <span>Engineering Telemetry (Protocol v2)</span>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close Telemetry Drawer"
            className="rounded-lg border border-white/10 bg-zinc-900/90 p-1.5 text-zinc-400 transition hover:bg-zinc-800 hover:text-zinc-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="grid shrink-0 grid-cols-2 gap-2.5 font-mono text-xs">
          <div className="rounded-xl border border-white/[0.08] bg-zinc-900/70 p-2.5">
            <div className="text-[10px] text-zinc-500">VAD Prob</div>
            <div className="mt-0.5 text-sm font-semibold text-zinc-100">
              {(latestMetrics?.vad_prob ?? 0).toFixed(2)}
            </div>
            <MiniSparkline values={metricsHistory.map((m) => m.vad_prob)} color="#22d3ee" />
          </div>
          <div className="rounded-xl border border-white/[0.08] bg-zinc-900/70 p-2.5">
            <div className="text-[10px] text-zinc-500">EOU Score</div>
            <div className="mt-0.5 text-sm font-semibold text-zinc-100">
              {(latestMetrics?.eou_score ?? 0).toFixed(2)}
            </div>
            <MiniSparkline values={metricsHistory.map((m) => m.eou_score)} color="#fbbf24" />
          </div>
          <div className="rounded-xl border border-white/[0.08] bg-zinc-900/70 p-2.5">
            <div className="text-[10px] text-zinc-500">Interrupt Score</div>
            <div className="mt-0.5 text-sm font-semibold text-zinc-100">
              {(latestMetrics?.interrupt_score ?? 0).toFixed(2)}
            </div>
            <MiniSparkline values={metricsHistory.map((m) => m.interrupt_score)} color="#f43f5e" />
          </div>
          <div className="rounded-xl border border-white/[0.08] bg-zinc-900/70 p-2.5">
            <div className="text-[10px] text-zinc-500">Clause TTFA</div>
            <div className="mt-0.5 text-sm font-semibold text-zinc-100">
              {(latestMetrics?.ttfa_ms ?? 0).toFixed(1)} ms
            </div>
            <MiniSparkline values={metricsHistory.map((m) => m.ttfa_ms)} color="#34d399" />
          </div>
          <div className="rounded-xl border border-white/[0.08] bg-zinc-900/70 p-2.5">
            <div className="text-[10px] text-zinc-500">TTS RTF</div>
            <div className="mt-0.5 text-sm font-semibold text-zinc-100">
              {(latestMetrics?.rtf ?? 0).toFixed(2)}x
            </div>
            <MiniSparkline values={metricsHistory.map((m) => m.rtf)} color="#a78bfa" />
          </div>
          <div className="rounded-xl border border-white/[0.08] bg-zinc-900/70 p-2.5">
            <div className="text-[10px] text-zinc-500">Ring Fill / ICE</div>
            <div className="mt-0.5 text-sm font-semibold text-zinc-100">
              {(latestMetrics?.ring_buffer_fill_ms ?? 0).toFixed(0)} ms
            </div>
            <div className="mt-1 text-[10px] text-emerald-400">
              {latestMetrics?.ice_state ?? 'local_ws'}
            </div>
          </div>
        </div>

        <div className="mt-4 flex min-h-0 flex-1 flex-col">
          <div className="mb-2 flex shrink-0 items-center justify-between font-mono text-[10px] uppercase text-zinc-400">
            <span>Protocol v2 Envelope Inspector</span>
            <span className="text-zinc-500">{eventLog.length} events</span>
          </div>
          <div className="mycom-scroll min-h-0 flex-1 space-y-1.5 overflow-y-auto rounded-xl border border-white/[0.08] bg-black/75 p-3 font-mono text-[11px]">
            {eventLog.length === 0 ? (
              <p className="py-6 text-center text-zinc-500">
                No Protocol v2 envelopes captured yet — connect or run a scenario.
              </p>
            ) : (
              eventLog
                .slice(-25)
                .reverse()
                .map((ev, idx) => (
                  <div key={idx} className="break-all border-b border-white/[0.04] pb-1 text-zinc-300 last:border-b-0">
                    <span className="text-amber-400">{ev.event_type}</span>{' '}
                    <span className="text-zinc-500">{JSON.stringify(ev)}</span>
                  </div>
                ))
            )}
          </div>
        </div>
      </aside>
    </>
  );
}
