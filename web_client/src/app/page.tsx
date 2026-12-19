'use client';

import React, { useMemo, useRef } from 'react';
import { Activity, Cpu, ShieldAlert, ShieldCheck } from 'lucide-react';
import { CallControls } from '@/components/CallControls';
import { IntentDAGVisualizer } from '@/components/IntentDAGVisualizer';
import { LatencyMeter } from '@/components/LatencyMeter';
import { MemoryDiffViewer } from '@/components/MemoryDiffViewer';
import { useAgentTelemetry } from '@/hooks/useAgentTelemetry';
import { useWebRTCCall } from '@/hooks/useWebRTCCall';

export default function FullDuplexAgentPage() {
  const sessionId = useMemo(() => 'sess_live_01', []);
  const enqueueRef = useRef<(pcmB64: string, epoch: number) => void>(() => {});
  const flushRef = useRef<(newEpoch?: number) => void>(() => {});

  const {
    telemetry,
    connect,
    disconnect,
    sendCommand,
    clearPendingConfirmation,
    ingestDataChannelJson,
  } = useAgentTelemetry(sessionId, {
    onAudioChunk: (chunk) => enqueueRef.current(chunk.pcm_b64, chunk.epoch),
    onBargeInFlush: (flush) => flushRef.current(flush.new_epoch),
  });

  const {
    callState,
    videoRef,
    startCall,
    stopCall,
    toggleMic,
    toggleCam,
    enqueueAgentAudio,
    flushPlayback,
  } = useWebRTCCall({
    livekitUrl: process.env.NEXT_PUBLIC_LIVEKIT_URL,
    livekitToken: process.env.NEXT_PUBLIC_LIVEKIT_TOKEN,
    onDataChannelMessage: ingestDataChannelJson,
    onAudioFrame: (pcmB64, timestampMs) => {
      sendCommand({ type: 'audio_frame', pcm_b64: pcmB64, timestamp_ms: timestampMs });
    },
    onVideoFrame: (jpegB64, width, height, timestampMs) => {
      sendCommand({
        type: 'video_frame',
        jpeg_b64: jpegB64,
        width,
        height,
        timestamp_ms: timestampMs,
      });
    },
    onPlaybackAck: (playedMs) => {
      sendCommand({ type: 'playback_ack', played_ms: playedMs });
    },
  });

  enqueueRef.current = enqueueAgentAudio;
  flushRef.current = flushPlayback;

  const handlePausePivotScenario = () => {
    sendCommand({ type: 'user_utterance', text: 'Check server A', is_post_pause: false });
    window.setTimeout(() => {
      sendCommand({
        type: 'user_utterance',
        text: 'wait, actually pull logs for server B first, and also check memory',
        is_post_pause: true,
      });
    }, 180);
  };

  const decision = telemetry.lastDecision;

  return (
    <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8 space-y-6">
      <header className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between border-b border-zinc-800/80 pb-4">
        <div>
          <div className="flex items-center gap-2 font-mono text-xs text-amber-400">
            <Cpu className="h-4 w-4" />
            SPECULATIVE STATE-GRAPH • DUAL-HORIZON MEMORY • EPISODIC INTENT DAG
          </div>
          <h1 className="mt-1 text-xl font-semibold tracking-tight text-zinc-100">
            Full-Duplex Multimodal Real-Time Calling Agent
          </h1>
        </div>

        <div className="flex items-center gap-2 font-mono text-xs">
          <span className="rounded-md border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-zinc-300">
            Session: {telemetry.sessionId}
          </span>
          <span className="rounded-md border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-emerald-400">
            Transport: {callState.transportMode}
          </span>
        </div>
      </header>

      {telemetry.connectionError && (
        <div className="flex items-center gap-2 rounded-lg border border-amber-500/40 bg-amber-950/30 px-3 py-2 font-mono text-xs text-amber-200">
          <ShieldAlert className="h-4 w-4 shrink-0" />
          <span>{telemetry.connectionError}</span>
        </div>
      )}

      {telemetry.pendingConfirmation && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-rose-500/50 bg-rose-950/30 px-4 py-3 font-mono text-xs text-rose-100">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-rose-400" />
            <span>{telemetry.pendingConfirmation.message}</span>
          </div>
          <div className="flex gap-2">
            <button
              type="button"
              onClick={() => {
                sendCommand({
                  type: 'confirm_tool',
                  intent_id: telemetry.pendingConfirmation?.intent_id,
                  approved: true,
                  confirmation_token: telemetry.pendingConfirmation?.confirmation_token,
                });
                clearPendingConfirmation();
              }}
              className="rounded bg-emerald-600 px-3 py-1 font-semibold text-white hover:bg-emerald-500"
            >
              Approve Execution
            </button>
            <button
              type="button"
              onClick={() => {
                sendCommand({
                  type: 'confirm_tool',
                  intent_id: telemetry.pendingConfirmation?.intent_id,
                  approved: false,
                });
                clearPendingConfirmation();
              }}
              className="rounded border border-zinc-700 bg-zinc-900 px-3 py-1 text-zinc-300 hover:bg-zinc-800"
            >
              Deny
            </button>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-5 space-y-5">
          <CallControls
            callState={callState}
            wsConnected={telemetry.connected}
            onConnectWs={connect}
            onDisconnectWs={disconnect}
            onStartMedia={startCall}
            onStopMedia={stopCall}
            onToggleMic={toggleMic}
            onToggleCam={toggleCam}
            onSendUtterance={(text, isPostPause) =>
              sendCommand({ type: 'user_utterance', text, is_post_pause: isPostPause })
            }
            onSimulateBackchannel={() => sendCommand({ type: 'simulate_backchannel', text: 'uh-huh' })}
            onSimulateBargeIn={() => sendCommand({ type: 'simulate_barge_in', played_ms: 1200 })}
            onRunPausePivotScenario={handlePausePivotScenario}
          />

          <section className="telemetry-panel p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Activity className="h-4 w-4 text-amber-400" />
                <h2 className="font-mono text-xs uppercase tracking-wider text-zinc-300">
                  Layer 2 Turn Arbitrator Signals
                </h2>
              </div>
              <span className="font-mono text-[11px] text-zinc-400">
                {decision ? `${decision.classification} (${(decision.confidence * 100).toFixed(0)}%)` : 'LISTENING'}
              </span>
            </div>

            {callState.camEnabled && (
              <video
                ref={videoRef}
                autoPlay
                muted
                playsInline
                className="w-full rounded-lg border border-zinc-800 bg-black aspect-video object-cover"
              />
            )}

            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 font-mono text-[11px]">
              <div className="rounded border border-zinc-800 bg-zinc-950 p-2">
                <div className="text-zinc-500">VAD Prob</div>
                <div className="text-zinc-100">{(decision?.signals.vad_prob ?? 0).toFixed(2)}</div>
              </div>
              <div className="rounded border border-zinc-800 bg-zinc-950 p-2">
                <div className="text-zinc-500">Interrupt I(t)</div>
                <div className="text-zinc-100">{(decision?.signals.interrupt_score ?? 0).toFixed(2)}</div>
              </div>
              <div className="rounded border border-zinc-800 bg-zinc-950 p-2">
                <div className="text-zinc-500">EOU / EOT(t)</div>
                <div className="text-zinc-100">
                  {(decision?.signals.eou_semantic_prob ?? 0).toFixed(2)} / {(decision?.signals.eot_score ?? 0).toFixed(2)}
                </div>
              </div>
              <div className="rounded border border-zinc-800 bg-zinc-950 p-2">
                <div className="text-zinc-500">Pitch Contour</div>
                <div className="text-zinc-100 truncate">{decision?.signals.pitch_contour ?? 'SILENT'}</div>
              </div>
              <div className="rounded border border-zinc-800 bg-zinc-950 p-2">
                <div className="text-zinc-500">Lip / Nod</div>
                <div className="text-zinc-100">
                  {(decision?.signals.lip_aperture_ratio ?? 0).toFixed(2)} / {decision?.signals.head_nod_detected ? 'NOD' : '—'}
                </div>
              </div>
              <div className="rounded border border-zinc-800 bg-zinc-950 p-2">
                <div className="text-zinc-500">Directive</div>
                <div className="text-amber-300 truncate">{decision?.action_directive ?? 'NONE'}</div>
              </div>
            </div>
          </section>
        </div>

        <div className="lg:col-span-7 space-y-5">
          <LatencyMeter latency={telemetry.latency} lastFlush={telemetry.lastFlush} />
          <MemoryDiffViewer dualHorizon={telemetry.dualHorizon} />
          <IntentDAGVisualizer intentDag={telemetry.intentDag} />
        </div>
      </div>
    </main>
  );
}
