'use client';

import React, { useState } from 'react';
import { ChevronDown, ChevronRight, GitBranch } from 'lucide-react';
import type { IntentDagSnapshotEvent, ProtocolIntentNode } from '@/contracts/protocolV2';
import { SpotlightSurface } from '@/components/SpotlightSurface';

interface IntentQueuePanelProps {
  dag: IntentDagSnapshotEvent | null;
}

const CARD_STYLES: Record<ProtocolIntentNode['status'], { card: string; dot: string }> = {
  ACTIVE: {
    card: 'border-emerald-500/50 bg-emerald-950/30 text-emerald-100 shadow-[0_0_18px_rgba(16,185,129,0.12)]',
    dot: 'border-emerald-400 bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.85)]',
  },
  PENDING: {
    card: 'border-amber-500/40 bg-amber-950/20 text-amber-100',
    dot: 'border-amber-400 bg-amber-400/75',
  },
  SUPERSEDED: {
    card: 'border-rose-500/25 bg-rose-950/15 text-rose-300/75',
    dot: 'border-rose-400/60 bg-zinc-950',
  },
  RESOLVED: {
    card: 'border-white/[0.06] bg-zinc-900/50 text-zinc-400',
    dot: 'border-zinc-600 bg-zinc-700',
  },
};

function IntentCard({ node }: { node: ProtocolIntentNode }) {
  const tone = CARD_STYLES[node.status];

  return (
    <div className="relative pl-5">
      {/* Vertical DAG connector rail + node anchor */}
      <span
        aria-hidden="true"
        className="absolute bottom-0 left-[7px] top-0 w-px bg-white/10"
      />
      <span
        aria-hidden="true"
        className={`absolute left-[3px] top-4 h-2.5 w-2.5 rounded-full border ${tone.dot}`}
      />
      <div data-testid={`intent-card-${node.intent_id}`} className={`rounded-xl border p-3 ${tone.card}`}>
        <div className="flex items-center justify-between gap-2 font-mono text-[10px] uppercase">
          <span className="font-semibold">
            {node.intent_id} · {node.status}
          </span>
          <div className="flex items-center gap-1.5">
            {node.depends_on && node.depends_on.length > 0 && (
              <span className="text-amber-300/80">after {node.depends_on.join(', ')}</span>
            )}
            {node.superseded_by && <span className="text-rose-400">-&gt; {node.superseded_by}</span>}
          </div>
        </div>
        <p className={`mt-1 text-xs leading-snug ${node.status === 'SUPERSEDED' ? 'line-through opacity-80' : ''}`}>
          {node.utterance_span}
        </p>
        {Object.keys(node.entities).length > 0 && (
          <div className="mt-2 flex flex-wrap gap-1">
            {Object.entries(node.entities).map(([k, v]) => (
              <span
                key={k}
                className="rounded border border-white/10 bg-black/40 px-1.5 py-0.5 font-mono text-[10px]"
              >
                {k}: {String(v)}
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

export function IntentQueuePanel({ dag }: IntentQueuePanelProps) {
  const [showResolved, setShowResolved] = useState(false);
  const nodes = dag?.nodes ?? [];
  const active = nodes.filter((n) => n.status === 'ACTIVE');
  const pending = nodes.filter((n) => n.status === 'PENDING');
  const superseded = nodes.filter((n) => n.status === 'SUPERSEDED');
  const resolved = nodes.filter((n) => n.status === 'RESOLVED');

  return (
    <aside aria-label="Multi-Context Intent Queue" className="flex min-h-0 flex-1 flex-col lg:h-full">
      <SpotlightSurface
        className="flex min-h-0 flex-1 flex-col p-4"
        spotlightColor="rgba(251, 191, 36, 0.06)"
      >
        <div className="relative z-10 mb-3 flex shrink-0 items-center justify-between gap-2 border-b border-white/[0.07] pb-2.5">
          <div className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-wider text-zinc-200">
            <GitBranch className="h-3.5 w-3.5 text-amber-400" />
            <span>Intent Queue DAG</span>
          </div>
          <span className="shrink-0 whitespace-nowrap rounded-full border border-amber-500/40 bg-amber-950/40 px-2.5 py-0.5 font-mono text-[10px] text-amber-300">
            {dag?.queued_count ?? pending.length} queued
          </span>
        </div>

        {nodes.length === 0 ? (
          <div className="relative z-10 flex flex-1 items-center justify-center py-8 text-center">
            <p className="max-w-xs font-mono text-xs leading-relaxed text-zinc-500">
              Actionable tasks, pause overrides, and stacked follow-ups map into the live execution DAG here.
            </p>
          </div>
        ) : (
          <div className="mycom-scroll relative z-10 flex-1 space-y-3.5 overflow-y-auto pr-1 min-h-0 max-h-[340px] lg:max-h-none">
            {active.length > 0 && (
              <div className="space-y-2">
                <div className="font-mono text-[10px] uppercase tracking-wider text-emerald-400">Active</div>
                {active.map((n) => (
                  <IntentCard key={n.intent_id} node={n} />
                ))}
              </div>
            )}

            {pending.length > 0 && (
              <div className="space-y-2">
                <div className="font-mono text-[10px] uppercase tracking-wider text-amber-400">
                  Queued ({pending.length})
                </div>
                {pending.map((n) => (
                  <IntentCard key={n.intent_id} node={n} />
                ))}
              </div>
            )}

            {superseded.length > 0 && (
              <div className="space-y-2">
                <div className="font-mono text-[10px] uppercase tracking-wider text-rose-400">Superseded</div>
                {superseded.map((n) => (
                  <IntentCard key={n.intent_id} node={n} />
                ))}
              </div>
            )}

            {resolved.length > 0 && (
              <div className="pt-1">
                <button
                  type="button"
                  onClick={() => setShowResolved((v) => !v)}
                  className="flex w-full items-center justify-between rounded-lg border border-white/[0.06] bg-zinc-900/50 px-2.5 py-1.5 font-mono text-[10px] uppercase tracking-wider text-zinc-400 hover:text-zinc-200"
                >
                  <span>Resolved ({resolved.length})</span>
                  {showResolved ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                </button>
                {showResolved && (
                  <div className="mt-2 space-y-2">
                    {resolved.map((n) => (
                      <IntentCard key={n.intent_id} node={n} />
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </SpotlightSurface>
    </aside>
  );
}
