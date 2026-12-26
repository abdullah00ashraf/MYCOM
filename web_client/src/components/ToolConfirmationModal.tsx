'use client';

import React, { useEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import { ShieldAlert } from 'lucide-react';
import type { ControlConfirmationRequiredEvent } from '@/contracts/protocolV2';

interface ToolConfirmationModalProps {
  confirmation: ControlConfirmationRequiredEvent | null;
  onDecision: (confirmationToken: string, approved: boolean) => void;
}

export function ToolConfirmationModal({ confirmation, onDecision }: ToolConfirmationModalProps) {
  const [secondsLeft, setSecondsLeft] = useState(60);

  useEffect(() => {
    if (!confirmation) return;
    const update = () => {
      const rem = Math.max(0, Math.ceil((confirmation.expires_at_ms - Date.now()) / 1000));
      setSecondsLeft(rem);
    };
    update();
    const id = window.setInterval(update, 1000);
    return () => window.clearInterval(id);
  }, [confirmation]);

  if (!confirmation || typeof document === 'undefined') return null;

  const isExpired = secondsLeft <= 0 || confirmation.expires_at_ms <= Date.now();

  return createPortal(
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Out-of-Band Tool Approval Required"
      className="fixed inset-0 z-[100] flex items-center justify-center bg-black/75 p-4 backdrop-blur-md"
    >
      <div className="w-full max-w-md rounded-2xl border border-amber-500/50 bg-[#0A0C12] p-5 shadow-[0_24px_80px_rgba(0,0,0,0.85)]">
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-2 text-amber-300">
            <ShieldAlert className="h-5 w-5 shrink-0" />
            <h2 className="font-mono text-sm font-semibold uppercase tracking-wide">
              Privileged Action Approval
            </h2>
          </div>
          <span className="rounded bg-rose-950/80 px-2 py-0.5 font-mono text-[10px] uppercase text-rose-300">
            {confirmation.risk_level} · {isExpired ? 'EXPIRED' : `${secondsLeft}s`}
          </span>
        </div>

        <p className="mt-3 text-sm text-zinc-200">{confirmation.human_summary}</p>

        <div className="mt-3 rounded-xl border border-white/10 bg-zinc-900/80 p-3 font-mono text-xs text-zinc-300">
          <div className="text-zinc-500">Tool: {confirmation.tool_name}</div>
          <pre className="mycom-scroll mt-1 overflow-x-auto text-[11px] text-amber-200">
            {JSON.stringify(confirmation.sanitized_args, null, 2)}
          </pre>
        </div>

        <div className="mt-4 flex justify-end gap-2">
          <button
            type="button"
            onClick={() => onDecision(confirmation.confirmation_token, false)}
            className="rounded-xl border border-white/10 bg-zinc-900 px-4 py-2 text-xs font-medium text-zinc-300 hover:bg-zinc-800"
          >
            Reject
          </button>
          <button
            type="button"
            disabled={isExpired}
            onClick={() => {
              if (!isExpired) {
                onDecision(confirmation.confirmation_token, true);
              }
            }}
            className="rounded-xl bg-emerald-500 px-4 py-2 text-xs font-semibold text-zinc-950 hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Approve Execution
          </button>
        </div>
      </div>
    </div>,
    document.body
  );
}
