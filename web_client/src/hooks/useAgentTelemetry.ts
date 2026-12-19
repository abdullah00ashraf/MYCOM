'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  AgentTelemetryPayload,
  BargeInFlushEvent,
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
  connectionError: string | null;
}

const DEFAULT_WS_BASE =
  process.env.NEXT_PUBLIC_AGENT_WS_URL ?? 'ws://localhost:8080';

export function useAgentTelemetry(sessionId: string) {
  const wsRef = useRef<WebSocket | null>(null);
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
    connectionError: null,
  });

  const handlePayload = useCallback((rawText: string) => {
    try {
      const parsed = JSON.parse(rawText) as AgentTelemetryPayload;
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
          default:
            return prev;
        }
      });
    } catch {
      // Ignore non-JSON keepalives
    }
  }, []);

  const connect = useCallback(() => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      return;
    }
    const url = `${DEFAULT_WS_BASE.replace(/\/$/, '')}/ws/call/${encodeURIComponent(sessionId)}`;
    const ws = new WebSocket(url);
    wsRef.current = ws;

    ws.onopen = () => {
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
        connectionError: `WebSocket unreachable at ${url}`,
      }));
    };

    ws.onclose = () => {
      setState((prev) => ({ ...prev, connected: false }));
    };
  }, [handlePayload, sessionId]);

  const disconnect = useCallback(() => {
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

  useEffect(() => {
    return () => {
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
    ingestDataChannelJson: handlePayload,
  };
}
