# Internal EventBus & WebRTC DataChannel Contracts

All payloads are defined in `services/agent_core/schemas.py` with strict Pydantic v2 validation (`extra="forbid"` on wire contracts) and mirrored in `web_client/src/types/telemetry.ts`.

## 1. Turn Arbitration Decision (`TURN_ARBITRATION_DECISION`)
```json
{
  "event_type": "TURN_ARBITRATION_DECISION",
  "timestamp_ms": 1732801204512,
  "classification": "BACKCHANNEL | THINKING_PAUSE | HARD_BARGE_IN | END_OF_TURN",
  "confidence": 0.93,
  "signals": {
    "vad_prob": 0.89,
    "speech_duration_ms": 260,
    "pitch_contour": "FLAT_AFFIRMATIVE",
    "eou_semantic_prob": 0.14,
    "lip_aperture_ratio": 0.31,
    "gaze_averted": false,
    "head_nod_detected": true
  },
  "action_directive": "CONTINUE_AGENT_PLAYBACK"
}
```

## 2. Word-Aligned TTS Telemetry & Dual-Horizon State (`DUAL_HORIZON_STATE`)
```json
{
  "turn_id": "turn_8841",
  "generation_state": "STREAMING | COMPLETED | INTERRUPTED | RECOVERED",
  "played_audio_ms": 1420,
  "speculative_tokens": [
    {"idx": 0, "word": "I", "start_ms": 0, "end_ms": 110, "committed": true}
  ],
  "committed_transcript_after_rollback": "I checked server alpha [INTERRUPTED_BY_USER]"
}
```

## 3. Episodic Intent DAG (`INTENT_DAG_UPDATE`)
```json
{
  "session_id": "sess_092a",
  "dag_version": 7,
  "nodes": [
    {
      "intent_id": "int_01",
      "utterance_span": "Check the logs for node A",
      "status": "SUPERSEDED",
      "superseded_by": "int_02",
      "entities": {"target_node": "node_A", "action": "check_logs"},
      "timestamp_ms": 1732801190000
    }
  ]
}
```

## 4. WebSocket Endpoints (`services/agent_core/main.py`)
- `GET /health` — Readiness, mode (`cascade`/`omni`), and subsystem latency summary.
- `WS /ws/call/{session_id}` — Bidirectional JSON + binary PCM frames (`16kHz` inbound, `24kHz` outbound) + DataChannel telemetry events (`TURN_ARBITRATION_DECISION`, `DUAL_HORIZON_STATE`, `INTENT_DAG_UPDATE`, `LATENCY_TELEMETRY`, `AGENT_AUDIO_CHUNK`, `BARGE_IN_FLUSH`).
