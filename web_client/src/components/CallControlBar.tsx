'use client';

import React, { useState } from 'react';
import {
  Camera,
  CameraOff,
  Mic,
  MicOff,
  PhoneCall,
  PhoneOff,
  Play,
  Scissors,
  Send,
} from 'lucide-react';
import type { BotVerbosity, InterruptionSensitivity } from '@/contracts/protocolV2';
import type { ReplayScenarioId } from '@/lib/contractReplaySimulator';

interface CallControlBarProps {
  mode: 'live' | 'replay';
  inCall: boolean;
  micEnabled: boolean;
  camEnabled: boolean;
  inputLevel: number;
  personaId: string;
  verbosity: BotVerbosity;
  sensitivity: InterruptionSensitivity;
  onStartCall: () => void;
  onEndCall: () => void;
  onToggleMic: () => void;
  onToggleCam: () => void;
  onManualBargeIn: () => void;
  onUpdateBotConfig: (
    personaId: string,
    verbosity: BotVerbosity,
    sensitivity: InterruptionSensitivity
  ) => void;
  onSendTextUtterance: (text: string, isPostPause: boolean) => void;
  onRunReplayScenario: (scenario: ReplayScenarioId) => void;
}

const SCENARIO_LABELS: { id: ReplayScenarioId; label: string }[] = [
  { id: 'normal_greeting_and_turn', label: '1. Greeting & Diagnostic Turn' },
  { id: 'backchannel_nod_bypass', label: '2. Backchannel "uh-huh" Bypass' },
  { id: 'pause_override_and_secondary_queue', label: '3. Tuesday -> Thursday + Queue' },
  { id: 'hard_barge_in_word_rollback', label: '4. Hard Barge-In Rollback' },
  { id: 'privileged_deploy_confirmation_flow', label: '5. Deploy Confirmation Gate' },
];

export function CallControlBar({
  mode,
  inCall,
  micEnabled,
  camEnabled,
  inputLevel,
  personaId,
  verbosity,
  sensitivity,
  onStartCall,
  onEndCall,
  onToggleMic,
  onToggleCam,
  onManualBargeIn,
  onUpdateBotConfig,
  onSendTextUtterance,
  onRunReplayScenario,
}: CallControlBarProps) {
  const [textInput, setTextInput] = useState('');
  const [postPause, setPostPause] = useState(false);
  const [selectedScenario, setSelectedScenario] = useState<ReplayScenarioId>(
    'hard_barge_in_word_rollback'
  );

  const submitText = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = textInput.trim();
    if (!cleaned) return;
    onSendTextUtterance(cleaned, postPause);
    setTextInput('');
  };

  return (
    <section
      aria-label="Call Controls"
      className="space-y-3 rounded-2xl border border-zinc-800/90 bg-zinc-950/90 p-4 shadow-xl"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {mode === 'live' &&
            (!inCall ? (
              <button
                type="button"
                onClick={onStartCall}
                className="inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white shadow hover:bg-emerald-500 transition"
              >
                <PhoneCall className="h-4 w-4" />
                Start Call
              </button>
            ) : (
              <button
                type="button"
                onClick={onEndCall}
                className="inline-flex items-center gap-2 rounded-xl bg-rose-600 px-4 py-2 text-xs font-semibold text-white shadow hover:bg-rose-500 transition"
              >
                <PhoneOff className="h-4 w-4" />
                End Call
              </button>
            ))}

          <button
            type="button"
            onClick={onToggleMic}
            aria-label="Toggle Microphone"
            className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs text-zinc-200 hover:bg-zinc-800"
          >
            {micEnabled ? (
              <Mic className="h-3.5 w-3.5 text-emerald-400" />
            ) : (
              <MicOff className="h-3.5 w-3.5 text-rose-400" />
            )}
            Mic
            <span className="ml-1 inline-block h-1.5 w-8 overflow-hidden rounded-full bg-zinc-800">
              <span
                className="block h-full bg-cyan-400 transition-all duration-75"
                style={{ width: `${Math.round(inputLevel * 100)}%` }}
              />
            </span>
          </button>

          <button
            type="button"
            onClick={onToggleCam}
            aria-label="Toggle Camera"
            className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs text-zinc-200 hover:bg-zinc-800"
          >
            {camEnabled ? (
              <Camera className="h-3.5 w-3.5 text-emerald-400" />
            ) : (
              <CameraOff className="h-3.5 w-3.5 text-zinc-500" />
            )}
            Camera
          </button>

          <button
            type="button"
            onClick={onManualBargeIn}
            className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-950/40 px-3 py-2 font-mono text-xs text-rose-300 hover:bg-rose-900/50"
          >
            <Scissors className="h-3.5 w-3.5" />
            Barge-In
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
          <select
            aria-label="Bot Persona"
            value={personaId}
            onChange={(e) => onUpdateBotConfig(e.target.value, verbosity, sensitivity)}
            className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-zinc-200"
          >
            <option value="aria_ops">Aria (Ops)</option>
            <option value="dev_copilot">Dev Copilot</option>
            <option value="concierge_warm">Concierge (Warm)</option>
          </select>

          <select
            aria-label="Interruption Sensitivity"
            value={sensitivity}
            onChange={(e) =>
              onUpdateBotConfig(personaId, verbosity, e.target.value as InterruptionSensitivity)
            }
            className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-zinc-200"
          >
            <option value="low">Sensitivity: Low</option>
            <option value="medium">Sensitivity: Medium</option>
            <option value="high">Sensitivity: High</option>
          </select>
        </div>
      </div>

      {mode === 'replay' ? (
        <div className="flex flex-wrap items-center gap-2 border-t border-zinc-800/80 pt-3">
          <select
            aria-label="Replay Scenario"
            value={selectedScenario}
            onChange={(e) => setSelectedScenario(e.target.value as ReplayScenarioId)}
            className="min-w-[260px] flex-1 rounded-xl border border-zinc-700 bg-zinc-900 px-3 py-2 font-mono text-xs text-zinc-100"
          >
            {SCENARIO_LABELS.map((item) => (
              <option key={item.id} value={item.id}>
                {item.label}
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={() => onRunReplayScenario(selectedScenario)}
            className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500"
          >
            <Play className="h-3.5 w-3.5" />
            Run Scenario
          </button>
        </div>
      ) : (
        <form onSubmit={submitText} className="flex flex-wrap items-center gap-2 border-t border-zinc-800/80 pt-3">
          <input
            type="text"
            value={textInput}
            onChange={(e) => setTextInput(e.target.value)}
            placeholder="Send spoken/text test turn (e.g. Check server alpha logs)..."
            className="min-w-[220px] flex-1 rounded-xl border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-500"
          />
          <label className="flex items-center gap-1.5 font-mono text-[11px] text-zinc-400">
            <input
              type="checkbox"
              checked={postPause}
              onChange={(e) => setPostPause(e.target.checked)}
              className="rounded border-zinc-700 bg-zinc-900"
            />
            post-pause
          </label>
          <button
            type="submit"
            disabled={!textInput.trim()}
            className="inline-flex items-center gap-1 rounded-xl border border-zinc-700 bg-zinc-800 px-3 py-2 text-xs font-medium text-zinc-100 hover:bg-zinc-700 disabled:opacity-40"
          >
            <Send className="h-3.5 w-3.5" />
            Send
          </button>
        </form>
      )}
    </section>
  );
}
