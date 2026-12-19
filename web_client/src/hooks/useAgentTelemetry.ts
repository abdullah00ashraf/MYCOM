'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  AgentAudioChunkEvent,
  AgentTelemetryPayload,
  BargeInFlushEvent,
  ConfirmationRequiredEvent,
  DualHorizonState,
  EpisodicIntentDAG,
  LatencyTelemetry,
  TurnArbitrationDecision,
} from '@/types/telemetry';

export interface TelemetryState {
  connected: boolean;
  sessionId: string;
  lastDecision: TurnArbitrationDecision | null;
  decisionHistory: TurnArbitrationDecision[];
  dualHorizon: DualHorizonState | null;
  intentDag: EpisodicIntentDAG | null;
  latency: LatencyTelemetry | null;
  latencyHistory: LatencyTelemetry[];
  lastFlush: BargeInFlushEvent | null;
  pendingConfirmation: ConfirmationRequiredEvent | null;
  connectionError: string | null;
}

export interface UseAgentTelemetryOptions {
  authToken?: string;
  onAudioChunk?: (chunk: AgentAudioChunkEvent) => void;
  onBargeInFlush?: (flush: BargeInFlushEvent) => void;
}

const DEFAULT_WS_BASE =
  process.env.NEXT_PUBLIC_AGENT_WS_URL ?? 'ws://localhost:8080';

export function useAgentTelemetry(
  sessionId: string,
  options?: UseAgentTelemetryOptions
) {
  const wsRef = useRef<WebSocket | null>(null);
  const manualCloseRef = useRef(false);
  const reconnectAttemptRef = useRef(0);
  const reconnectTimerRef = useRef<number | null>(null);
  const optionsRef = useRef(options);
  optionsRef.current = options;

  const [state, setState] = useState<TelemetryState>({
    connected: false,
    sessionId,
    lastDecision: null,
    decisionHistory: [],
    dualHorizon: null,
    intentDag: null,
    latency: null,
    latencyHistory: [],
    lastFlush: null,
    pendingConfirmation: null,
    connectionError: null,
  });

  const handlePayload = useCallback((rawText: string) => {
    try {
      const parsed = JSON.parse(rawText) as AgentTelemetryPayload;
      if (parsed.event_type === 'AGENT_AUDIO_CHUNK') {
        optionsRef.current?.onAudioChunk?.(parsed);
        return;
      }
      if (parsed.event_type === 'BARGE_IN_FLUSH') {
        optionsRef.current?.onBargeInFlush?.(parsed);
      }

      setState((prev) => {
        switch (parsed.event_type) {
          case 'TURN_ARBITRATION_DECISION':
            return {
              ...prev,
              lastDecision: parsed,
              decisionHistory: [parsed, ...prev.decisionHistory].slice(0, 20),
            };
          case 'DUAL_HORIZON_STATE':
            return { ...prev, dualHorizon: parsed };
          case 'INTENT_DAG_UPDATE':
            return { ...prev, intentDag: parsed };
          case 'LATENCY_TELEMETRY':
            return {
              ...prev,
              latency: parsed,
              latencyHistory: [...prev.latencyHistory, parsed].slice(-30),
            };
          case 'BARGE_IN_FLUSH':
            return { ...prev, lastFlush: parsed };
          case 'CONFIRMATION_REQUIRED':
            return { ...prev, pendingConfirmation: parsed };
          case 'ERROR':
            return { ...prev, connectionError: `${parsed.code}: ${parsed.detail}` };
          default:
            return prev;
        }
      });
    } catch {
      // Ignore non-JSON keepalives
    }
  }, []);

  const connect = useCallback(async () => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      return;
    }
    manualCloseRef.current = false;
    let token =
      optionsRef.current?.authToken ??
      process.env.NEXT_PUBLIC_AGENT_AUTH_TOKEN ??
      '';
    if (!token) {
      try {
        const httpBase = DEFAULT_WS_BASE.replace(/^ws(s?):\/\//, 'http$1://').replace(/\/$/, '');
        const res = await fetch(`${httpBase}/auth/token?session_id=${encodeURIComponent(sessionId)}`, {
          method: 'POST',
        });
        if (res.ok) {
          const data = (await res.json()) as { token?: string };
          token = data.token ?? '';
        }
      } catch {
        // Proceed cleanly so onerror reports connection failure
      }
    }
    const qs = token ? `?token=${encodeURIComponent(token)}` : '';
    const url = `${DEFAULT_WS_BASE.replace(/\/$/, '')}/ws/call/${encodeURIComponent(sessionId)}${qs}`;
    const ws = new WebSocket(url);
    wsRef.current = ws;

    ws.onopen = () => {
      reconnectAttemptRef.current = 0;
      setState((prev) => ({ ...prev, connected: true, connectionError: null }));
    };

    ws.onmessage = (event) => {
      if (typeof event.data === 'string') {
        handlePayload(event.data);
      }
    };

    ws.onerror = () => {
      setState((prev) => ({
        ...prev,
        connected: false,
        connectionError: `WebSocket connection error at ${DEFAULT_WS_BASE}`,
      }));
    };

    ws.onclose = () => {
      setState((prev) => ({ ...prev, connected: false }));
      if (!manualCloseRef.current && reconnectAttemptRef.current < 5) {
        const delayMs = Math.min(8000, 500 * 2 ** reconnectAttemptRef.current);
        reconnectAttemptRef.current += 1;
        reconnectTimerRef.current = window.setTimeout(() => {
          connect();
        }, delayMs);
      }
    };
  }, [handlePayload, sessionId]);

  const disconnect = useCallback(() => {
    manualCloseRef.current = true;
    if (reconnectTimerRef.current !== null) {
      window.clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setState((prev) => ({ ...prev, connected: false }));
  }, []);

  const sendCommand = useCallback((payload: Record<string, unknown>) => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      return false;
    }
    ws.send(JSON.stringify(payload));
    return true;
  }, []);

  const clearPendingConfirmation = useCallback(() => {
    setState((prev) => ({ ...prev, pendingConfirmation: null }));
  }, []);

  useEffect(() => {
    return () => {
      manualCloseRef.current = true;
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
      }
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, []);

  return {
    telemetry: state,
    connect,
    disconnect,
    sendCommand,
    clearPendingConfirmation,
    ingestDataChannelJson: handlePayload,
  };
}
