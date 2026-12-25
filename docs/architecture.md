# Architecture: Full-Duplex Multimodal Real-Time Calling Agent

## 1. Three-Plane Asynchronous Execution Model

Rather than a blocking `VAD -> STT -> LLM -> TTS` chain, `services/agent_core` decouples processing across three asynchronous event planes on [`event_bus.py`](../services/agent_core/event_bus.py):

1. **Control / Interrupt Plane (`Plane.CONTROL`, Priority 0):**
   - Driven by Layer 2 ([`decision_fusion.py`](../services/agent_core/arbitrator/decision_fusion.py)).
   - A `HARD_BARGE_IN` preempts pending `DATA` and `FEEDBACK` dispatches to atomically execute:
     1. `audio_ring_buffer.flush()` (O(1) read-pointer reset + epoch bump, `< 1 ms` measured).
     2. Cancel active TTS producer/consumer `asyncio.Task` and abort streaming SSE HTTP requests via `cancel_event`.
     3. Invoke `RollbackEngine.rollback_on_interrupt()` against `DualHorizonStore`, storing any discarded tail in `last_dropped_suffix` / 6-second `recovery_cache`.
     4. Cancel in-flight `ToolExecutor` tasks bound to interrupted or superseded intents.

2. **Data Plane (`Plane.DATA`, Priority 1):**
   - Streams inbound `20 ms` `16 kHz` PCM frames and adaptive `1–2 FPS` video frames into Perception (`whisper_streaming.py` with `240 ms` decode stride + single-flight lock, and `omni_encoder.py` building `OmniTurnPacket` payloads when `AGENT_EXECUTION_MODE=omni`) and Layer 2 extractors (`vad_engine.py`, `prosody_analyzer.py`, `visual_cues.py`, `eou_classifier.py`).
   - Streams outbound `24 kHz` TTS PCM chunks stamped with `(turn_id, epoch, word_alignments)` via bounded producer-consumer queuing (`asyncio.Queue(maxsize=3)`), splicing cached openers ([`opener_cache.py`](../services/agent_core/synthesis/opener_cache.py)) cleanly ahead of dynamically synthesized progressive clauses ([`kokoro_engine.py`](../services/agent_core/synthesis/kokoro_engine.py)).

3. **Playback Feedback Plane (`Plane.FEEDBACK`, Priority 2):**
   - Consumes monotonic `turn_id`-fenced playback watermarks `T_played` from [`audio-duplex-worklet.js`](../web_client/public/audio-duplex-worklet.js) / [`alignment_tracker.py`](../services/agent_core/synthesis/alignment_tracker.py).
   - Continuously promotes words whose 50% acoustic midpoint has elapsed (`start_ms + 0.5 * (end_ms - start_ms) <= T_played`) from `Speculative Buffer` to `Committed History`.

## 2. Layer & Subsystem Ownership

| Layer | Directory | Core Responsibility |
| :--- | :--- | :--- |
| Transport | `services/agent_core/transport/` | LiveKit WebRTC (`livekit` + `livekit-api`), O(1) flushable `AudioRingBuffer` with underrun/overflow tracking, DataChannel sync |
| Arbitrator | `services/agent_core/arbitrator/` | Silero VAD v5 ONNX (`80 Hz` HPF + AGC + hysteresis + PLC), F0/RMS prosody, MediaPipe `RunningMode.VIDEO` landmarks/blendshapes, pure-backchannel suppression, EOU & DecisionFusion |
| Bot & Contracts | `services/agent_core/bot/`, `contracts/` | Persona registry ([`bot_personas.yaml`](../config/bot_personas.yaml)), FSM lifecycle, incremental `speech_formatter.py`, `ProactiveTimers`, frozen `?protocol=v2` schema |
| Perception | `services/agent_core/perception/` | Stride-throttled LocalAgreement-2 Whisper ASR (`faster-whisper`), multimodal `OmniFrameEncoder` |
| Reasoning & Tools | `services/agent_core/reasoning/` | Prefix-friendly `<untrusted_caller_data>` `PromptAssembler` (including `OmniTurnPacket` image blocks), speculative prefetch, `StreamingLLMClient`, real `ToolExecutor` (`psutil` telemetry, bounded PII-redacted log tail, deploy SHA-256 receipts, notification spool) |
| Memory & DAG | `services/agent_core/memory/` | Dual-Horizon Store, 50% word-boundary rollback, sliding-archive `IntentDAGManager`, slot-conflict + LLM `IntentReconciler`, PII-redacted `RedisCheckpointStore` |
| Synthesis | `services/agent_core/synthesis/` | OpenVINO Kokoro INT8 IR (`pred_dur` tensor word timing, CPU `2`-thread default), `OpenerAudioCache`, strict `ChatterboxEngine(allow_fallback=False)` guard, 6 s prosodic recovery |

## 3. Security Boundaries

- `/ws/call/{session_id}` accepts `?protocol=v2` (or defaults to legacy `v1`) only after HS256 JWT validation; unauthenticated/mismatched sessions close with `4401` before session allocation.
- `/auth/token` returns `403` whenever `ENV` / `AGENT_ENV` != `development`; non-dev startup fails fast on default keys/secrets, plaintext `ws://`, or wildcard `*` CORS origins.
- Privileged actions (`deploy`) dispatch an out-of-band `control.confirmation_required` challenge containing a secret `confirmation_token`; spoken phrases (`"yes I confirm"`) cannot bypass token verification.
