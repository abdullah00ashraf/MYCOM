'use client';

import React from 'react';
import { GitBranch } from 'lucide-react';
import type { EpisodicIntentDAG, IntentStatus } from '@/types/telemetry';

interface IntentDAGVisualizerProps {
  intentDag: EpisodicIntentDAG | null;
}

const STATUS_STYLE: Record<IntentStatus, string> = {
  ACTIVE: 'border-emerald-500/60 bg-emerald-950/40 text-emerald-200',
  PENDING: 'border-amber-500/50 bg-amber-950/30 text-amber-200',
  SUPERSEDED: 'border-rose-500/40 bg-rose-950/30 text-rose-300 opacity-70',
  RESOLVED: 'border-zinc-700 bg-zinc-900/60 text-zinc-400',
};

export function IntentDAGVisualizer({ intentDag }: IntentDAGVisualizerProps) {
  const nodes = intentDag?.nodes ?? [];

  return (
    <section className="telemetry-panel p-4 space-y-4">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <GitBranch className="h-4 w-4 text-amber-400" />
          <h2 className="font-mono text-xs uppercase tracking-wider text-zinc-300">
            Episodic Intent DAG Visualizer
          </h2>
        </div>
        <span className="rounded border border-zinc-700 bg-zinc-900 px-2 py-0.5 font-mono text-[11px] text-zinc-300">
          v{intentDag?.dag_version ?? 0} • {nodes.length} nodes
        </span>
      </div>

      {nodes.length === 0 ? (
        <div className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-4 font-mono text-xs text-zinc-500">
          No intents tracked yet. Run &quot;Pause &amp; Pivot DAG&quot; or send a multi-clause turn.
        </div>
      ) : (
        <div className="space-y-2.5">
          {nodes.map((node) => (
            <div
              key={node.intent_id}
              className={`rounded-lg border p-3 transition ${STATUS_STYLE[node.status]}`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                <div className="flex items-center gap-2">
                  <span className="font-bold">{node.intent_id}</span>
                  <span className="rounded bg-black/30 px-1.5 py-0.5 text-[10px]">
                    {node.status}
                  </span>
                  <span className="text-[10px] opacity-75">P{node.priority}</span>
                </div>

                <div className="flex items-center gap-2 text-[10px]">
                  {node.superseded_by && (
                    <span className="text-rose-300">superseded_by -&gt; {node.superseded_by}</span>
                  )}
                  {node.depends_on.length > 0 && (
                    <span className="text-amber-300">
                      depends_on: {node.depends_on.join(', ')}
                    </span>
                  )}
                </div>
              </div>

              <p
                className={`mt-1.5 text-xs ${
                  node.status === 'SUPERSEDED' ? 'line-through' : ''
                }`}
              >
                {node.utterance_span}
              </p>

              {Object.keys(node.entities).length > 0 && (
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {Object.entries(node.entities).map(([k, v]) => (
                    <span
                      key={k}
                      className="rounded border border-white/10 bg-black/30 px-1.5 py-0.5 font-mono text-[10px]"
                    >
                      {k}: {String(v)}
                    </span>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
