'use client';

import React, { useEffect, useRef, useState } from 'react';
import { Activity, Radio, ShieldAlert } from 'lucide-react';
import { BotPresenceStage } from '@/components/BotPresenceStage';
import { CallControlBar } from '@/components/CallControlBar';
import { CallerVideoPiP } from '@/components/CallerVideoPiP';
import { DuplexTranscript } from '@/components/DuplexTranscript';
import { IntentQueuePanel } from '@/components/IntentQueuePanel';
import { TelemetryDrawer } from '@/components/TelemetryDrawer';
import { ToolConfirmationModal } from '@/components/ToolConfirmationModal';
import type { BotVerbosity, InterruptionSensitivity } from '@/contracts/protocolV2';
import { useAgentTelemetry } from '@/hooks/useAgentTelemetry';
import { useWebRTCCall } from '@/hooks/useWebRTCCall';

const PERSONA_NAMES: Record<string, string> = {
  aria_ops: 'Aria (Ops)',
  dev_copilot: 'Dev Copilot',
  concierge_warm: 'Concierge (Warm)',
};

function createFreshSessionId(): string {
  return `sess_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
}

export default function FullDuplexAgentPage() {
  const [sessionId, setSessionId] = useState('sess_live_boot');
  const [mode, setMode] = useState<'live' | 'replay'>('live');
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [personaId, setPersonaId] = useState('aria_ops');
  const [verbosity, setVerbosity] = useState<BotVerbosity>('concise');
  const [sensitivity, setSensitivity] = useState<InterruptionSensitivity>('medium');

  useEffect(() => {
    setSessionId(createFreshSessionId());
  }, []);

  const enqueueRef = useRef<(pcmB64: string, epoch: number, turnId?: string) => void>(() => {});
  const flushRef = useRef<(newEpoch?: number) => void>(() => {});
  const audioSeqRef = useRef(0);
  const activeTurnRef = useRef('turn_idle');

  const {
    telemetry,
    connect,
    disconnect,
    sendCommand,
    clearPendingConfirmation,
    ingestDataChannelJson,
    runReplayScenario,
    handleReplayConfirmation,
    resetSessionState,
  } = useAgentTelemetry(sessionId, {
    onAudioChunk: (chunk) => enqueueRef.current(chunk.pcm_b64, chunk.epoch, chunk.turn_id),
    onBargeInFlush: (flush) => flushRef.current(flush.epoch),
  });

  activeTurnRef.current = telemetry.activeTurnId || 'turn_idle';

  const {
    callState,
    videoRef,
    startCall,
    stopCall,
    toggleMic,
    toggleCam,
    ensureAudioOutput,
    enqueueAgentAudio,
    flushPlayback,
    getMicAnalyser,
    getBotAnalyser,
  } = useWebRTCCall({
    livekitUrl: process.env.NEXT_PUBLIC_LIVEKIT_URL,
    livekitToken: process.env.NEXT_PUBLIC_LIVEKIT_TOKEN,
    onDataChannelMessage: ingestDataChannelJson,
    onAudioFrame: (pcmB64, timestampMs) => {
      audioSeqRef.current += 1;
      sendCommand({
        type: 'audio.pcm_chunk',
        pcm_b64: pcmB64,
        seq: audioSeqRef.current,
        timestamp_ms: timestampMs,
        transcript_hint: null,
      });
    },
    onVideoFrame: (jpegB64, width, height, timestampMs) => {
      sendCommand({
        type: 'video.keyframe',
        jpeg_b64: jpegB64,
        frame_timestamp_ms: timestampMs,
        width,
        height,
      });
    },
    onPlaybackAck: (playedMs, turnId) => {
      sendCommand({
        type: 'audio.playback_ack',
        turn_id: turnId || activeTurnRef.current,
        played_audio_ms: playedMs,
        client_jitter_ms: 0,
      });
    },
  });

  enqueueRef.current = enqueueAgentAudio;
  flushRef.current = flushPlayback;

  const handleStartLiveCall = async () => {
    try {
      await connect();
    } catch {
      return;
    }
    await startCall(false);
    sendCommand({ type: 'control.call_lifecycle', action: 'start_call' });
  };

  const handleSendTextUtterance = async (text: string, isPostPause: boolean) => {
    await ensureAudioOutput();
    const sent = sendCommand({
      type: 'control.user_utterance',
      text,
      is_post_pause: isPostPause,
    });
    if (!sent) {
      try {
        await connect();
        sendCommand({ type: 'control.user_utterance', text, is_post_pause: isPostPause });
      } catch {
        // connectionError banner surfaces WS failure cleanly
      }
    }
  };

  const handleEndLiveCall = async () => {
    sendCommand({ type: 'control.call_lifecycle', action: 'end_call' });
    await stopCall();
    disconnect();
  };

  const handleNewSession = async () => {
    if (telemetry.connected) {
      sendCommand({ type: 'control.call_lifecycle', action: 'end_call' });
    }
    await stopCall();
    disconnect();
    resetSessionState();
    setSessionId(createFreshSessionId());
  };

  const handleToggleMic = () => {
    const nextMuted = callState.micEnabled;
    toggleMic();
    sendCommand({
      type: 'control.call_lifecycle',
      action: nextMuted ? 'mute' : 'unmute',
    });
  };

  const handleManualBargeIn = () => {
    if (mode === 'replay') {
      runReplayScenario('hard_barge_in_word_rollback');
      return;
    }
    sendCommand({ type: 'control.call_lifecycle', action: 'manual_barge_in' });
  };

  const handleBotConfigUpdate = (
    nextPersona: string,
    nextVerbosity: BotVerbosity,
    nextSensitivity: InterruptionSensitivity
  ) => {
    setPersonaId(nextPersona);
    setVerbosity(nextVerbosity);
    setSensitivity(nextSensitivity);
    const voiceMap: Record<string, string> = {
      aria_ops: 'af_heart',
      dev_copilot: 'am_adam',
      concierge_warm: 'bf_emma',
    };
    sendCommand({
      type: 'control.bot_config_update',
      persona_id: nextPersona,
      voice_id: voiceMap[nextPersona] ?? 'af_heart',
      verbosity: nextVerbosity,
      interruption_sensitivity: nextSensitivity,
    });
  };

  const handleConfirmDecision = (confirmationToken: string, approved: boolean) => {
    if (mode === 'replay') {
      handleReplayConfirmation(confirmationToken, approved);
      return;
    }
    sendCommand({
      type: 'control.confirm_tool_execution',
      confirmation_token: confirmationToken,
      approved,
    });
    clearPendingConfirmation();
  };

  return (
    <main
      className={`mx-auto flex min-h-screen flex-col gap-3.5 px-4 py-3.5 transition-[padding] duration-200 sm:px-6 lg:h-screen lg:overflow-hidden lg:pl-8 ${
        drawerOpen ? 'max-w-full lg:pr-[29.5rem]' : 'max-w-7xl lg:pr-8'
      }`}
    >
      {/* Top Status Bar */}
      <header className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] pb-3">
        <div className="flex min-w-0 items-center gap-3">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-emerald-500/40 bg-emerald-950/50 text-emerald-300">
            <Radio className="h-4 w-4" />
          </div>
          <div className="min-w-0">
            <h1 className="truncate text-sm font-semibold tracking-tight text-zinc-100 sm:text-base">
              MYCOM · Full-Duplex Autonomous Calling Agent
            </h1>
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-zinc-400">
              <span>{PERSONA_NAMES[personaId] ?? personaId}</span>
              <span>·</span>
              <span className={telemetry.connected ? 'text-emerald-400' : 'text-zinc-500'}>
                {mode === 'replay' ? 'Contract Replay Simulator' : telemetry.connected ? 'WS v2 Live' : 'Offline'}
              </span>
              {telemetry.latestMetrics && (
                <>
                  <span>·</span>
                  <span>RTT {telemetry.latestMetrics.ws_rtt_ms.toFixed(0)}ms</span>
                  <span>·</span>
                  <span>{telemetry.latestMetrics.ice_state}</span>
                </>
              )}
            </div>
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-2 font-mono text-xs">
          <div className="inline-flex rounded-xl border border-white/10 bg-zinc-900/90 p-0.5">
            <button
              type="button"
              onClick={() => setMode('live')}
              className={`whitespace-nowrap rounded-lg px-3 py-1.5 transition ${
                mode === 'live' ? 'bg-zinc-800 text-white' : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              Live Backend
            </button>
            <button
              type="button"
              onClick={() => setMode('replay')}
              className={`whitespace-nowrap rounded-lg px-3 py-1.5 transition ${
                mode === 'replay' ? 'bg-indigo-600 text-white' : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              Replay Demo
            </button>
          </div>

          <button
            type="button"
            onClick={() => setDrawerOpen((v) => !v)}
            aria-expanded={drawerOpen}
            aria-pressed={drawerOpen}
            className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-xl border px-3 py-1.5 transition ${
              drawerOpen
                ? 'border-amber-500/50 bg-amber-950/45 text-amber-200 shadow-[0_0_16px_rgba(245,158,11,0.18)]'
                : 'border-white/10 bg-zinc-900/90 text-zinc-200 hover:bg-zinc-800'
            }`}
          >
            <Activity className="h-3.5 w-3.5 text-amber-400" />
            Telemetry
          </button>
        </div>
      </header>

      {(telemetry.connectionError || callState.mediaError) && (
        <div className="flex shrink-0 items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-950/30 px-3.5 py-2 font-mono text-xs text-rose-200">
          <ShieldAlert className="h-4 w-4 shrink-0" />
          <span>{telemetry.connectionError || callState.mediaError}</span>
        </div>
      )}

      {/* Main Split Stage: Presence + Transcript (Left 8 cols) & Intent Queue (Right 4 cols) */}
      <div className="grid min-h-0 flex-1 grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="flex min-h-0 flex-col gap-4 lg:col-span-8">
          <BotPresenceStage
            botState={telemetry.botState}
            stateReason={telemetry.stateReason}
            personaName={PERSONA_NAMES[personaId] ?? personaId}
            wsAudioRms={telemetry.wsAudioRms}
            getMicAnalyser={getMicAnalyser}
            getBotAnalyser={getBotAnalyser}
          >
            <CallerVideoPiP
              videoRef={videoRef}
              camEnabled={callState.camEnabled}
              fpsMode={callState.videoFpsMode}
              lipAperture={telemetry.latestMetrics?.lip_aperture ?? 0}
              gazeAversion={telemetry.latestMetrics?.gaze_aversion ?? 0}
              headNodDetected={telemetry.botState === 'BACKCHANNEL_ACK'}
            />
          </BotPresenceStage>

          <DuplexTranscript turns={telemetry.turns} />
        </div>

        <div className="flex min-h-0 flex-col lg:col-span-4">
          <IntentQueuePanel dag={telemetry.intentDag} />
        </div>
      </div>

      <div className="sticky bottom-2 z-20 shrink-0 lg:static">
        <CallControlBar
          mode={mode}
          inCall={callState.inCall || telemetry.connected}
          micEnabled={callState.micEnabled}
          camEnabled={callState.camEnabled}
          inputLevel={callState.inputLevel}
          personaId={personaId}
          verbosity={verbosity}
          sensitivity={sensitivity}
          onStartCall={() => void handleStartLiveCall()}
          onEndCall={() => void handleEndLiveCall()}
          onToggleMic={handleToggleMic}
          onToggleCam={toggleCam}
          onManualBargeIn={handleManualBargeIn}
          onUpdateBotConfig={handleBotConfigUpdate}
          onSendTextUtterance={(text, isPostPause) => void handleSendTextUtterance(text, isPostPause)}
          onRunReplayScenario={runReplayScenario}
          onNewSession={() => void handleNewSession()}
        />
      </div>

      <TelemetryDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        latestMetrics={telemetry.latestMetrics}
        metricsHistory={telemetry.metricsHistory}
        eventLog={telemetry.eventLog}
      />

      <ToolConfirmationModal
        confirmation={telemetry.pendingConfirmation}
        onDecision={handleConfirmDecision}
      />
    </main>
  );
}
