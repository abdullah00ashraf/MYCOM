'use client';

import React, { useState } from 'react';
import { Mic, MicOff, PhoneCall, PhoneOff, Send, Video, VideoOff, Zap } from 'lucide-react';
import type { WebRTCCallState } from '@/hooks/useWebRTCCall';

interface CallControlsProps {
  callState: WebRTCCallState;
  wsConnected: boolean;
  onConnectWs: () => void;
  onDisconnectWs: () => void;
  onStartMedia: (withVideo: boolean) => void;
  onStopMedia: () => void;
  onToggleMic: () => void;
  onToggleCam: () => void;
  onSendUtterance: (text: string, isPostPause: boolean) => void;
  onSimulateBackchannel: () => void;
  onSimulateBargeIn: () => void;
  onRunPausePivotScenario: () => void;
}

export function CallControls({
  callState,
  wsConnected,
  onConnectWs,
  onDisconnectWs,
  onStartMedia,
  onStopMedia,
  onToggleMic,
  onToggleCam,
  onSendUtterance,
  onSimulateBackchannel,
  onSimulateBargeIn,
  onRunPausePivotScenario,
}: CallControlsProps) {
  const [draftText, setDraftText] = useState('Check server A');
  const [isPostPause, setIsPostPause] = useState(false);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = draftText.trim();
    if (!cleaned) return;
    onSendUtterance(cleaned, isPostPause);
    setDraftText('');
  };

  return (
    <section className="telemetry-panel p-4 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <span
            className={`h-2.5 w-2.5 rounded-full ${
              wsConnected ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]' : 'bg-zinc-600'
            }`}
          />
          <h2 className="font-mono text-xs uppercase tracking-wider text-zinc-300">
            Layer 1 Transport & Call Controls
          </h2>
        </div>

        <div className="flex items-center gap-2 text-xs font-mono">
          <span className="rounded border border-zinc-700 bg-zinc-900 px-2 py-0.5 text-zinc-300">
            AEC: {callState.aecActive ? 'ON' : 'OFF'}
          </span>
          <span className="rounded border border-zinc-700 bg-zinc-900 px-2 py-0.5 text-amber-400">
            {callState.videoFpsMode}
          </span>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        {!wsConnected ? (
          <button
            type="button"
            onClick={onConnectWs}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-2 text-xs font-semibold text-white hover:bg-emerald-500 transition"
          >
            <PhoneCall className="h-3.5 w-3.5" />
            Connect Agent WS
          </button>
        ) : (
          <button
            type="button"
            onClick={onDisconnectWs}
            className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600/90 px-3 py-2 text-xs font-semibold text-white hover:bg-rose-500 transition"
          >
            <PhoneOff className="h-3.5 w-3.5" />
            Disconnect WS
          </button>
        )}

        {!callState.inCall ? (
          <button
            type="button"
            onClick={() => onStartMedia(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-800 transition"
          >
            <Mic className="h-3.5 w-3.5 text-amber-400" />
            Start Mic + Video
          </button>
        ) : (
          <button
            type="button"
            onClick={onStopMedia}
            className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs font-medium text-rose-200 hover:bg-rose-900/40 transition"
          >
            Stop Local Media
          </button>
        )}

        <button
          type="button"
          onClick={onToggleMic}
          className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-900/80 px-2.5 py-2 text-xs text-zinc-300 hover:bg-zinc-800"
        >
          {callState.micEnabled ? <Mic className="h-3.5 w-3.5 text-emerald-400" /> : <MicOff className="h-3.5 w-3.5 text-rose-400" />}
          Mic
        </button>

        <button
          type="button"
          onClick={onToggleCam}
          className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-900/80 px-2.5 py-2 text-xs text-zinc-300 hover:bg-zinc-800"
        >
          {callState.camEnabled ? <Video className="h-3.5 w-3.5 text-emerald-400" /> : <VideoOff className="h-3.5 w-3.5 text-zinc-500" />}
          Cam
        </button>
      </div>

      {/* Audio energy meter */}
      <div className="space-y-1">
        <div className="flex justify-between font-mono text-[11px] text-zinc-400">
          <span>Inbound Audio RMS</span>
          <span>{Math.round(callState.inputLevel * 100)}%</span>
        </div>
        <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
          <div
            className="h-full bg-gradient-to-r from-emerald-500 via-amber-400 to-rose-500 transition-all duration-75"
            style={{ width: `${Math.round(callState.inputLevel * 100)}%` }}
          />
        </div>
      </div>

      {/* Push-to-interrupt & full-duplex test triggers */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 pt-1">
        <button
          type="button"
          onClick={onSimulateBackchannel}
          disabled={!wsConnected}
          className="rounded-lg border border-emerald-500/30 bg-emerald-950/30 px-2.5 py-2 text-left font-mono text-[11px] text-emerald-300 hover:bg-emerald-950/50 disabled:opacity-40 transition"
        >
          <div className="font-semibold">Backchannel (&quot;uh-huh&quot;)</div>
          <div className="text-zinc-400">Verify non-interrupt bypass</div>
        </button>

        <button
          type="button"
          onClick={onSimulateBargeIn}
          disabled={!wsConnected}
          className="rounded-lg border border-rose-500/40 bg-rose-950/30 px-2.5 py-2 text-left font-mono text-[11px] text-rose-300 hover:bg-rose-950/50 disabled:opacity-40 transition"
        >
          <div className="flex items-center gap-1 font-semibold">
            <Zap className="h-3 w-3" /> Push-to-Interrupt
          </div>
          <div className="text-zinc-400">Flush ring buffer &amp; rollback</div>
        </button>

        <button
          type="button"
          onClick={onRunPausePivotScenario}
          disabled={!wsConnected}
          className="rounded-lg border border-amber-500/30 bg-amber-950/30 px-2.5 py-2 text-left font-mono text-[11px] text-amber-300 hover:bg-amber-950/50 disabled:opacity-40 transition"
        >
          <div className="font-semibold">Pause &amp; Pivot DAG</div>
          <div className="text-zinc-400">Server A -&gt; B + Memory</div>
        </button>
      </div>

      <form onSubmit={handleSubmit} className="flex flex-col sm:flex-row gap-2">
        <input
          type="text"
          value={draftText}
          onChange={(e) => setDraftText(e.target.value)}
          placeholder="Inject caller utterance..."
          className="flex-1 rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-amber-500 focus:outline-none"
        />
        <label className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-2 font-mono text-[11px] text-zinc-300 cursor-pointer">
          <input
            type="checkbox"
            checked={isPostPause}
            onChange={(e) => setIsPostPause(e.target.checked)}
            className="accent-amber-500"
          />
          Post-Pause
        </label>
        <button
          type="submit"
          disabled={!wsConnected}
          className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-amber-500 px-3.5 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-400 disabled:opacity-40 transition"
        >
          <Send className="h-3.5 w-3.5" />
          Send Turn
        </button>
      </form>

      {callState.mediaError && (
        <p className="rounded border border-rose-500/40 bg-rose-950/30 px-2.5 py-1.5 font-mono text-[11px] text-rose-300">
          {callState.mediaError}
        </p>
      )}
    </section>
  );
}
