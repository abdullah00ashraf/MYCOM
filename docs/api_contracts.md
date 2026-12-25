# HTTP, WebSocket `?protocol=v2` & Internal EventBus Contracts

All `?protocol=v2` wire messages are frozen in [`contracts/duplex_protocol_v2.json`](../contracts/duplex_protocol_v2.json) (`contract_version: 2.0.0`), validated strictly (`extra="forbid"`) in Pydantic ([`protocol_v2.py`](../services/agent_core/contracts/protocol_v2.py)) and mirrored in Zod ([`protocolV2.ts`](../web_client/src/contracts/protocolV2.ts)).

---

## 1. HTTP & WebSocket Endpoints (`services/agent_core/main.py`)

| Endpoint | Method | Auth / Behavior |
| :--- | :--- | :--- |
| `/health` | `GET` | Execution mode (`cascade` \| `omni`), active sessions, LiveKit availability, `opener_cache_clips`, `default_greeting_cached` |
| `/metrics` | `GET` | Prometheus telemetry (`CONTENT_TYPE_LATEST`) |
| `/auth/token?session_id=...` | `POST` | Issues HS256 JWT (`exp` 900s) **strictly when `ENV=development` and `AGENT_ENV=development`**; returns `403` in `staging` / `production` |
| `/ws/call/{session_id}` | `WS` | Requires valid HS256 JWT via `?token=` or `Authorization: Bearer ...` (`4401` on failure). Accepts immediately after JWT verification. Append `?protocol=v2` for typed v2 events (omitting uses legacy v1 envelopes for backward compatibility) |

---

## 2. Typed `?protocol=v2` WebSocket Envelopes

### Bot Lifecycle States (`bot_states`)
`IDLE`, `CONNECTING`, `GREETING`, `LISTENING`, `THINKING`, `SPEAKING`, `BACKCHANNEL_ACK`, `RECOVERING_BARGE_IN`, `AWAITING_CONFIRMATION`, `WRAPPING_UP`.

### Client -> Server Envelopes (`client_envelopes`)
- `audio.pcm_chunk`: Base64 `16 kHz` `pcm_s16le` frame, monotonic `seq`, `timestamp_ms`, optional `transcript_hint`.
- `video.keyframe`: Adaptive `1–2 FPS` base64 JPEG (`jpeg_b64`, `frame_timestamp_ms`, `width`, `height`).
- `audio.playback_ack`: Client `AudioWorkletNode` watermark (`turn_id`, `played_audio_ms`, `client_jitter_ms`).
- `control.call_lifecycle`: Actions `start_call`, `end_call`, `mute`, `unmute`, `manual_barge_in`.
- `control.bot_config_update`: `persona_id`, `voice_id`, `verbosity` (`concise` | `balanced` | `detailed`), `interruption_sensitivity` (`low` | `medium` | `high`).
- `control.user_utterance`: Explicit utterance injection (`text`, `is_post_pause`).
- `control.confirm_tool_execution`: Out-of-band approval payload (`confirmation_token`, `approved`).

### Server -> Client Envelopes (`server_envelopes`)
- `bot.state_changed`: `{state, reason, turn_id, timestamp_ms, audio_rms}`.
- `transcript.word_stream`: `{turn_id, speaker, words: [{word, start_ms, end_ms, status}], is_final}`.
- `transcript.rollback_applied`: `{turn_id, interrupted_at_ms, committed_text, dropped_unspoken_text, flush_ms}`.
- `audio.tts_chunk`: `{turn_id, epoch, sample_rate_hz: 24000, pcm_b64, is_final}`.
- `control.barge_in_flush`: `{turn_id, epoch, reason, flush_ms}`.
- `control.confirmation_required`: `{confirmation_token, tool_name, sanitized_args, risk_level, expires_at_ms, human_summary, intent_id}`.
- `intent.dag_snapshot`: `{nodes: [{intent_id, utterance_span, status, entities, updated_at_ms}], active_intent_id, queued_count}`.
- `telemetry.metrics_tick`: `{vad_prob, eou_score, interrupt_score, lip_aperture, gaze_aversion, ring_buffer_fill_ms, ttfa_ms, rtf, ice_state, ws_rtt_ms}`.
- `control.error`: `{code, detail}` (e.g., `INVALID_PAYLOAD` on malformed JSON).
