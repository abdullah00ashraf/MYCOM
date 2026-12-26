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
  RotateCcw,
  Scissors,
  Send,
  SlidersHorizontal,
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
  onNewSession?: () => void;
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
  onNewSession,
}: CallControlBarProps) {
  const [textInput, setTextInput] = useState('');
  const [postPause, setPostPause] = useState(false);
  const [mobileConfigOpen, setMobileConfigOpen] = useState(false);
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

  const bargeInActive = mode === 'replay' || inCall;

  return (
    <section
      aria-label="Call Controls"
      className="shrink-0 space-y-2.5 rounded-2xl border border-white/[0.10] bg-[#0B0D13]/95 p-3 shadow-[0_14px_45px_rgba(0,0,0,0.65)] backdrop-blur-xl sm:px-4"
    >
      {/* Floating Capsule Dock Row */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5 sm:gap-2">
          {mode === 'live' ? (
            !inCall ? (
              <button
                type="button"
                onClick={onStartCall}
                className="inline-flex items-center gap-2 rounded-full bg-emerald-500 px-4 py-2 text-xs font-semibold text-zinc-950 shadow-[0_0_20px_rgba(16,185,129,0.35)] transition hover:bg-emerald-400"
              >
                <PhoneCall className="h-3.5 w-3.5" />
                Start Call
              </button>
            ) : (
              <button
                type="button"
                onClick={onEndCall}
                className="inline-flex items-center gap-2 rounded-full bg-rose-600 px-4 py-2 text-xs font-semibold text-white shadow-[0_0_20px_rgba(225,29,72,0.35)] transition hover:bg-rose-500"
              >
                <PhoneOff className="h-3.5 w-3.5" />
                End Call
              </button>
            )
          ) : (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-indigo-500/35 bg-indigo-950/50 px-3 py-1.5 font-mono text-[11px] font-medium text-indigo-200">
              <span className="h-1.5 w-1.5 rounded-full bg-indigo-400" />
              Replay Sandbox
            </span>
          )}

          <button
            type="button"
            onClick={onToggleMic}
            aria-label="Toggle Microphone"
            className="relative inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-zinc-900/90 px-3 py-1.5 text-xs text-zinc-200 transition hover:border-white/20 hover:bg-zinc-800"
          >
            {micEnabled ? (
              <Mic className="h-3.5 w-3.5 text-emerald-400" />
            ) : (
              <MicOff className="h-3.5 w-3.5 text-rose-400" />
            )}
            <span>Mic</span>
            <span className="ml-0.5 inline-block h-1.5 w-7 overflow-hidden rounded-full bg-zinc-800">
              <span
                className="block h-full bg-cyan-400 transition-all duration-75"
                style={{ width: `${Math.round(inputLevel * 100)}%` }}
              />
            </span>
            {inCall && micEnabled && (
              <span
                aria-hidden="true"
                className="absolute -bottom-0.5 left-1/2 h-1 w-1 -translate-x-1/2 rounded-full bg-emerald-400"
              />
            )}
          </button>

          <button
            type="button"
            onClick={onToggleCam}
            aria-label="Toggle Camera"
            className="relative inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-zinc-900/90 px-3 py-1.5 text-xs text-zinc-200 transition hover:border-white/20 hover:bg-zinc-800"
          >
            {camEnabled ? (
              <Camera className="h-3.5 w-3.5 text-emerald-400" />
            ) : (
              <CameraOff className="h-3.5 w-3.5 text-zinc-500" />
            )}
            <span className="hidden xs:inline sm:inline">Camera</span>
            {camEnabled && (
              <span
                aria-hidden="true"
                className="absolute -bottom-0.5 left-1/2 h-1 w-1 -translate-x-1/2 rounded-full bg-emerald-400"
              />
            )}
          </button>

          <span aria-hidden="true" className="mx-0.5 hidden h-5 w-px bg-white/10 sm:inline-block" />

          <button
            type="button"
            onClick={onManualBargeIn}
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 font-mono text-xs transition ${
              bargeInActive
                ? 'border-rose-500/45 bg-rose-950/50 text-rose-200 hover:bg-rose-900/60'
                : 'border-white/[0.08] bg-zinc-900/60 text-zinc-400 hover:border-rose-500/30 hover:text-rose-300'
            }`}
          >
            <Scissors className="h-3.5 w-3.5" />
            <span>Barge-In</span>
          </button>

          <button
            type="button"
            onClick={() => setMobileConfigOpen((v) => !v)}
            aria-expanded={mobileConfigOpen}
            aria-label="Toggle Voice Settings"
            className="inline-flex items-center gap-1 rounded-full border border-white/10 bg-zinc-900/90 px-2.5 py-1.5 font-mono text-[11px] text-zinc-300 sm:hidden"
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            <span>Tuning</span>
          </button>
        </div>

        {/* Persona / Verbosity / Sensitivity / Session Controls (inline on desktop, collapsible on mobile) */}
        <div
          className={`${
            mobileConfigOpen ? 'flex w-full pt-1' : 'hidden'
          } flex-wrap items-center gap-1.5 font-mono text-[11px] sm:flex sm:w-auto sm:pt-0`}
        >
          <select
            id="bot-persona-select"
            name="personaId"
            aria-label="Bot Persona"
            value={personaId}
            onChange={(e) => onUpdateBotConfig(e.target.value, verbosity, sensitivity)}
            className="rounded-xl border border-white/10 bg-zinc-900/90 px-2.5 py-1.5 text-zinc-200 focus:border-cyan-500/60 focus:outline-none"
          >
            <option value="aria_ops">Aria (Ops)</option>
            <option value="dev_copilot">Dev Copilot</option>
            <option value="concierge_warm">Concierge (Warm)</option>
          </select>

          <select
            id="bot-verbosity-select"
            name="verbosity"
            aria-label="Bot Verbosity"
            value={verbosity}
            onChange={(e) =>
              onUpdateBotConfig(personaId, e.target.value as BotVerbosity, sensitivity)
            }
            className="rounded-xl border border-white/10 bg-zinc-900/90 px-2.5 py-1.5 text-zinc-200 focus:border-cyan-500/60 focus:outline-none"
          >
            <option value="concise">Verbosity: Concise</option>
            <option value="balanced">Verbosity: Balanced</option>
            <option value="detailed">Verbosity: Detailed</option>
          </select>

          <select
            id="bot-sensitivity-select"
            name="sensitivity"
            aria-label="Interruption Sensitivity"
            value={sensitivity}
            onChange={(e) =>
              onUpdateBotConfig(personaId, verbosity, e.target.value as InterruptionSensitivity)
            }
            className="rounded-xl border border-white/10 bg-zinc-900/90 px-2.5 py-1.5 text-zinc-200 focus:border-cyan-500/60 focus:outline-none"
          >
            <option value="low">Sensitivity: Low</option>
            <option value="medium">Sensitivity: Medium</option>
            <option value="high">Sensitivity: High</option>
          </select>

          {onNewSession && (
            <button
              type="button"
              onClick={onNewSession}
              aria-label="New Session"
              className="inline-flex items-center gap-1 rounded-xl border border-white/10 bg-zinc-900/90 px-2.5 py-1.5 text-zinc-300 transition hover:border-white/20 hover:bg-zinc-800 hover:text-white"
            >
              <RotateCcw className="h-3 w-3" />
              <span>New Session</span>
            </button>
          )}
        </div>
      </div>

      {/* Prompt / Replay Input Strip */}
      {mode === 'replay' ? (
        <div className="flex items-center gap-2 border-t border-white/[0.06] pt-2.5">
          <select
            id="replay-scenario-select"
            name="replayScenario"
            aria-label="Replay Scenario"
            value={selectedScenario}
            onChange={(e) => setSelectedScenario(e.target.value as ReplayScenarioId)}
            className="min-w-0 flex-1 rounded-xl border border-white/10 bg-zinc-900/90 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-indigo-500/60 focus:outline-none"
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
            className="inline-flex shrink-0 items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-indigo-500"
          >
            <Play className="h-3.5 w-3.5" />
            Run Scenario
          </button>
        </div>
      ) : (
        <form onSubmit={submitText} className="flex items-center gap-2 border-t border-white/[0.06] pt-2.5">
          <input
            id="caller-test-input"
            name="callerUtterance"
            type="text"
            value={textInput}
            onChange={(e) => setTextInput(e.target.value)}
            placeholder="Send spoken/text test turn (e.g. Check server alpha logs)..."
            className="min-w-0 flex-1 rounded-xl border border-white/10 bg-zinc-900/90 px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-emerald-500/50 focus:outline-none"
          />
          <label
            htmlFor="post-pause-toggle"
            className="relative inline-flex shrink-0 cursor-pointer items-center gap-1.5 rounded-xl border border-white/10 bg-zinc-900/80 px-2.5 py-1.5 font-mono text-[11px] text-zinc-300 transition hover:border-white/20"
          >
            <input
              id="post-pause-toggle"
              name="isPostPause"
              type="checkbox"
              checked={postPause}
              onChange={(e) => setPostPause(e.target.checked)}
              className="peer sr-only"
            />
            <span
              aria-hidden="true"
              className="h-2.5 w-2.5 rounded-full border border-zinc-500 bg-zinc-800 transition peer-checked:border-amber-400 peer-checked:bg-amber-400 peer-checked:shadow-[0_0_8px_rgba(251,191,36,0.75)]"
            />
            <span className="whitespace-nowrap">post-pause</span>
          </label>
          <button
            type="submit"
            disabled={!textInput.trim()}
            className="inline-flex shrink-0 items-center gap-1 rounded-xl border border-emerald-500/35 bg-emerald-950/60 px-3.5 py-2 text-xs font-medium text-emerald-100 transition hover:bg-emerald-900/70 disabled:border-white/10 disabled:bg-zinc-800/70 disabled:text-zinc-500"
          >
            <Send className="h-3.5 w-3.5" />
            Send
          </button>
        </form>
      )}
    </section>
  );
}
