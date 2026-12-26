'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import {
  type AudioTtsChunkEvent,
  type BotLifecycleState,
  type ClientEnvelope,
  type ControlBargeInFlushEvent,
  type ControlConfirmationRequiredEvent,
  type IntentDagSnapshotEvent,
  type ServerEnvelope,
  type TelemetryMetricsTickEvent,
  parseClientEnvelope,
  parseServerEnvelope,
} from '@/contracts/protocolV2';
import type { TranscriptTurnView } from '@/components/DuplexTranscript';
import { type ReplayScenarioId, buildReplayScenario } from '@/lib/contractReplaySimulator';

export interface TelemetryStateV2 {
  connected: boolean;
  sessionId: string;
  botState: BotLifecycleState;
  stateReason: string;
  activeTurnId: string;
  wsAudioRms: number;
  turns: TranscriptTurnView[];
  intentDag: IntentDagSnapshotEvent | null;
  pendingConfirmation: ControlConfirmationRequiredEvent | null;
  latestMetrics: TelemetryMetricsTickEvent | null;
  metricsHistory: TelemetryMetricsTickEvent[];
  lastFlush: ControlBargeInFlushEvent | null;
  eventLog: ServerEnvelope[];
  connectionError: string | null;
}

export interface UseAgentTelemetryOptions {
  authToken?: string;
  onAudioChunk?: (chunk: AudioTtsChunkEvent) => void;
  onBargeInFlush?: (flush: ControlBargeInFlushEvent) => void;
}

const DEFAULT_WS_BASE =
  process.env.NEXT_PUBLIC_AGENT_WS_URL ?? process.env.NEXT_PUBLIC_WS_BASE ?? 'ws://localhost:8080';
const DEFAULT_API_BASE =
  process.env.NEXT_PUBLIC_API_BASE ??
  DEFAULT_WS_BASE.replace(/^ws(s?):\/\//, 'http$1://').replace(/\/$/, '');

export function useAgentTelemetry(sessionId: string, options?: UseAgentTelemetryOptions) {
  const wsRef = useRef<WebSocket | null>(null);
  const connectInFlightRef = useRef<Promise<void> | null>(null);
  const manualCloseRef = useRef(false);
  const reconnectAttemptRef = useRef(0);
  const reconnectTimerRef = useRef<number | null>(null);
  const replayTimersRef = useRef<number[]>([]);
  const optionsRef = useRef(options);
  optionsRef.current = options;

  const [state, setState] = useState<TelemetryStateV2>({
    connected: false,
    sessionId,
    botState: 'IDLE',
    stateReason: 'Ready',
    activeTurnId: '',
    wsAudioRms: 0,
    turns: [],
    intentDag: null,
    pendingConfirmation: null,
    latestMetrics: null,
    metricsHistory: [],
    lastFlush: null,
    eventLog: [],
    connectionError: null,
  });

  const clearReplayTimers = useCallback(() => {
    for (const id of replayTimersRef.current) {
      window.clearTimeout(id);
    }
    replayTimersRef.current = [];
  }, []);

  const applyServerEnvelope = useCallback((envelope: ServerEnvelope) => {
    if (envelope.event_type === 'audio.tts_chunk') {
      optionsRef.current?.onAudioChunk?.(envelope);
      return;
    }
    if (envelope.event_type === 'control.barge_in_flush') {
      optionsRef.current?.onBargeInFlush?.(envelope);
    }

    setState((prev) => {
      const nextLog = [...prev.eventLog, envelope].slice(-60);

      switch (envelope.event_type) {
        case 'bot.state_changed':
          return {
            ...prev,
            botState: envelope.state,
            stateReason: envelope.reason,
            activeTurnId: envelope.turn_id || prev.activeTurnId,
            wsAudioRms: envelope.audio_rms,
            eventLog: nextLog,
          };

        case 'transcript.word_stream': {
          const idx = prev.turns.findIndex(
            (t) => t.turn_id === envelope.turn_id && t.speaker === envelope.speaker
          );
          // Empty final user word stream retracts an aborted speculative ASR turn
          if (envelope.speaker === 'user' && envelope.is_final && envelope.words.length === 0) {
            if (idx < 0) {
              return { ...prev, eventLog: nextLog };
            }
            return {
              ...prev,
              turns: prev.turns.filter((_, i) => i !== idx),
              eventLog: nextLog,
            };
          }
          const nextTurn: TranscriptTurnView = {
            turn_id: envelope.turn_id,
            speaker: envelope.speaker,
            words: envelope.words,
            is_final: envelope.is_final,
            rollback: idx >= 0 ? prev.turns[idx].rollback : undefined,
          };
          const nextTurns =
            idx >= 0
              ? prev.turns.map((t, i) => (i === idx ? nextTurn : t))
              : [...prev.turns, nextTurn].slice(-30);
          return { ...prev, turns: nextTurns, eventLog: nextLog };
        }

        case 'transcript.rollback_applied': {
          const droppedSet = new Set(
            envelope.dropped_unspoken_text
              .split(/\s+/)
              .map((w) => w.trim().toLowerCase())
              .filter(Boolean)
          );
          const nextTurns = prev.turns.map((turn) => {
            if (turn.turn_id !== envelope.turn_id || turn.speaker !== 'bot') {
              return turn;
            }
            const committedClean = envelope.committed_text
              .replace('[INTERRUPTED_BY_USER]', '')
              .trim()
              .split(/\s+/)
              .filter(Boolean);
            const updatedWords = turn.words.map((w, idx) => {
              const spokenByPrefix = idx < committedClean.length;
              const isDropped =
                !spokenByPrefix &&
                (w.status === 'speculative' || droppedSet.has(w.word.toLowerCase()));
              return {
                ...w,
                status: spokenByPrefix ? ('spoken' as const) : isDropped ? ('rolled_back' as const) : w.status,
              };
            });
            return { ...turn, words: updatedWords, is_final: true, rollback: envelope };
          });
          return { ...prev, turns: nextTurns, eventLog: nextLog };
        }

        case 'intent.dag_snapshot':
          return { ...prev, intentDag: envelope, eventLog: nextLog };

        case 'control.confirmation_required':
          return { ...prev, pendingConfirmation: envelope, eventLog: nextLog };

        case 'control.barge_in_flush':
          return { ...prev, lastFlush: envelope, eventLog: nextLog };

        case 'telemetry.metrics_tick':
          return {
            ...prev,
            latestMetrics: envelope,
            metricsHistory: [...prev.metricsHistory, envelope].slice(-30),
            eventLog: nextLog,
          };

        case 'control.error':
          return {
            ...prev,
            connectionError: `${envelope.code}: ${envelope.detail}`,
            eventLog: nextLog,
          };

        default:
          return { ...prev, eventLog: nextLog };
      }
    });
  }, []);

  const handlePayload = useCallback(
    (rawText: string) => {
      try {
        const parsed = parseServerEnvelope(rawText);
        applyServerEnvelope(parsed);
      } catch {
        // Ignore non-v2 noise gracefully
      }
    },
    [applyServerEnvelope]
  );

  const connect = useCallback(async (): Promise<void> => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      return;
    }
    if (connectInFlightRef.current) {
      return connectInFlightRef.current;
    }
    if (reconnectTimerRef.current !== null) {
      window.clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    manualCloseRef.current = false;
    let token = optionsRef.current?.authToken ?? process.env.NEXT_PUBLIC_AGENT_AUTH_TOKEN ?? '';
    const connectPromise = (async () => {
      if (!token) {
        try {
          const httpBase = DEFAULT_API_BASE.replace(/\/$/, '');
          const res = await fetch(`${httpBase}/auth/token?session_id=${encodeURIComponent(sessionId)}`, {
            method: 'POST',
          });
          if (res.ok) {
            const data = (await res.json()) as { token?: string };
            token = data.token ?? '';
          }
        } catch {
          // Leave empty so WS reports connection state cleanly
        }
      }
      const params = new URLSearchParams({ protocol: 'v2' });
      if (token) params.set('token', token);
      const url = `${DEFAULT_WS_BASE.replace(/\/$/, '')}/ws/call/${encodeURIComponent(sessionId)}?${params.toString()}`;

      await new Promise<void>((resolve, reject) => {
        const ws = new WebSocket(url);
        wsRef.current = ws;
        let settled = false;

        ws.onopen = () => {
          if (wsRef.current !== ws) {
            ws.close();
            return;
          }
          reconnectAttemptRef.current = 0;
          setState((prev) => ({
            ...prev,
            connected: true,
            botState: 'CONNECTING',
            stateReason: 'ws_connected',
            connectionError: null,
          }));
          if (!settled) {
            settled = true;
            resolve();
          }
        };

        ws.onmessage = (event) => {
          if (wsRef.current !== ws) return;
          if (typeof event.data === 'string') {
            handlePayload(event.data);
          }
        };

        ws.onerror = () => {
          if (wsRef.current !== ws) return;
          setState((prev) => ({
            ...prev,
            connected: false,
            connectionError: `WebSocket connection error at ${DEFAULT_WS_BASE}`,
          }));
          if (!settled) {
            settled = true;
            reject(new Error(`WebSocket connection error at ${DEFAULT_WS_BASE}`));
          }
        };

        ws.onclose = () => {
          if (wsRef.current !== ws) return;
          setState((prev) => ({ ...prev, connected: false }));
          if (!settled) {
            settled = true;
            reject(new Error(`WebSocket closed before open at ${DEFAULT_WS_BASE}`));
          }
          if (!manualCloseRef.current && reconnectAttemptRef.current < 5) {
            const delayMs = Math.min(8000, 500 * 2 ** reconnectAttemptRef.current);
            reconnectAttemptRef.current += 1;
            reconnectTimerRef.current = window.setTimeout(() => {
              void connect().catch(() => undefined);
            }, delayMs);
          }
        };
      });
    })();
    connectInFlightRef.current = connectPromise;
    try {
      await connectPromise;
    } finally {
      if (connectInFlightRef.current === connectPromise) {
        connectInFlightRef.current = null;
      }
    }
  }, [handlePayload, sessionId]);

  const disconnect = useCallback(() => {
    manualCloseRef.current = true;
    clearReplayTimers();
    if (reconnectTimerRef.current !== null) {
      window.clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setState((prev) => ({
      ...prev,
      connected: false,
      botState: 'IDLE',
      stateReason: 'disconnected',
    }));
  }, [clearReplayTimers]);

  const sendCommand = useCallback((command: ClientEnvelope) => {
    const validated = parseClientEnvelope(command);
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      return false;
    }
    ws.send(JSON.stringify(validated));
    return true;
  }, []);

  const clearPendingConfirmation = useCallback(() => {
    setState((prev) => ({ ...prev, pendingConfirmation: null }));
  }, []);

  const resetReplaySession = useCallback(() => {
    clearReplayTimers();
    setState((prev) => ({
      ...prev,
      sessionId,
      botState: 'IDLE',
      stateReason: 'Ready',
      activeTurnId: '',
      wsAudioRms: 0,
      turns: [],
      intentDag: null,
      pendingConfirmation: null,
      latestMetrics: null,
      metricsHistory: [],
      lastFlush: null,
      eventLog: [],
      connectionError: null,
    }));
  }, [clearReplayTimers, sessionId]);

  const runReplayScenario = useCallback(
    (scenario: ReplayScenarioId) => {
      resetReplaySession();
      const steps = buildReplayScenario(scenario);
      for (const step of steps) {
        const tid = window.setTimeout(() => {
          applyServerEnvelope(step.envelope);
        }, step.delayMs);
        replayTimersRef.current.push(tid);
      }
    },
    [applyServerEnvelope, resetReplaySession]
  );

  const handleReplayConfirmation = useCallback(
    (confirmationToken: string, approved: boolean) => {
      clearPendingConfirmation();
      applyServerEnvelope(
        parseServerEnvelope({
          event_type: 'bot.state_changed',
          state: 'SPEAKING',
          reason: approved ? 'deploy_confirmed' : 'deploy_cancelled',
          turn_id: 'turn_sec_ack',
          timestamp_ms: Date.now(),
          audio_rms: 0.25,
        })
      );
      applyServerEnvelope(
        parseServerEnvelope({
          event_type: 'transcript.word_stream',
          turn_id: 'turn_sec_ack',
          speaker: 'bot',
          words: [
            {
              word: approved ? 'Deployment queued for production.' : 'Deployment cancelled safely.',
              start_ms: 0,
              end_ms: 600,
              status: 'spoken',
            },
          ],
          is_final: true,
        })
      );
      void confirmationToken;
    },
    [applyServerEnvelope, clearPendingConfirmation]
  );

  useEffect(() => {
    return () => {
      manualCloseRef.current = true;
      clearReplayTimers();
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
      }
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, [clearReplayTimers]);

  return {
    telemetry: state,
    connect,
    disconnect,
    sendCommand,
    clearPendingConfirmation,
    ingestDataChannelJson: handlePayload,
    runReplayScenario,
    handleReplayConfirmation,
    applyServerEnvelope,
    resetSessionState: resetReplaySession,
  };
}
