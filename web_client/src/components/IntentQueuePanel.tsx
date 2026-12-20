'use client';

import React, { useState } from 'react';
import { ChevronDown, ChevronRight, GitBranch } from 'lucide-react';
import type { IntentDagSnapshotEvent, ProtocolIntentNode } from '@/contracts/protocolV2';

interface IntentQueuePanelProps {
  dag: IntentDagSnapshotEvent | null;
}

function IntentCard({ node }: { node: ProtocolIntentNode }) {
  const styles: Record<ProtocolIntentNode['status'], string> = {
    ACTIVE: 'border-emerald-500/60 bg-emerald-950/35 text-emerald-100 shadow-[0_0_16px_rgba(16,185,129,0.12)]',
    PENDING: 'border-amber-500/40 bg-amber-950/25 text-amber-100',
    SUPERSEDED: 'border-rose-500/30 bg-rose-950/20 text-rose-300/75',
    RESOLVED: 'border-zinc-800 bg-zinc-900/50 text-zinc-400',
  };

  return (
    <div data-testid={`intent-card-${node.intent_id}`} className={`rounded-xl border p-3 ${styles[node.status]}`}>
      <div className="flex items-center justify-between font-mono text-[10px] uppercase">
        <span className="font-semibold">
          {node.intent_id} · {node.status}
        </span>
        {node.superseded_by && <span className="text-rose-400">-&gt; {node.superseded_by}</span>}
      </div>
      <p className={`mt-1 text-xs ${node.status === 'SUPERSEDED' ? 'line-through' : ''}`}>
        {node.utterance_span}
      </p>
      {Object.keys(node.entities).length > 0 && (
        <div className="mt-2 flex flex-wrap gap-1">
          {Object.entries(node.entities).map(([k, v]) => (
            <span
              key={k}
              className="rounded border border-white/10 bg-black/35 px-1.5 py-0.5 font-mono text-[10px]"
            >
              {k}: {String(v)}
            </span>
          ))}
        </div>
      )}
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
    <aside
      aria-label="Multi-Context Intent Queue"
      className="flex flex-col space-y-4 rounded-2xl border border-zinc-800/80 bg-zinc-950/85 p-4 shadow-lg"
    >
      <div className="flex items-center justify-between border-b border-zinc-800/80 pb-2">
        <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-zinc-200">
          <GitBranch className="h-3.5 w-3.5 text-amber-400" />
          Intent Queue DAG
        </div>
        <span className="rounded-full border border-amber-500/40 bg-amber-950/40 px-2 py-0.5 font-mono text-[10px] text-amber-300">
          {dag?.queued_count ?? pending.length} queued
        </span>
      </div>

      {nodes.length === 0 ? (
        <p className="py-4 font-mono text-xs text-zinc-500">
          Multi-context intents and pause overrides appear here live.
        </p>
      ) : (
        <div className="space-y-3">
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
                className="flex w-full items-center justify-between font-mono text-[10px] uppercase tracking-wider text-zinc-400 hover:text-zinc-200"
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
    </aside>
  );
}
