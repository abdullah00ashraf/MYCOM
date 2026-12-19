# Architecture: Full-Duplex Multimodal Real-Time Calling Agent

## 1. Three-Plane Asynchronous Execution Model

Rather than a blocking `VAD -> STT -> LLM -> TTS` chain, `services/agent_core` decouples processing across three asynchronous event planes on `event_bus.py`:

1. **Control / Interrupt Plane (`Plane.CONTROL`, Priority 0):**
   - Driven by Layer 2 (`decision_fusion.py`).
   - A `HARD_BARGE_IN` preempts pending `DATA` and `FEEDBACK` dispatches to synchronously execute:
     1. `audio_ring_buffer.flush()` (`< 15 ms` hard ceiling, O(1) read-pointer reset + epoch bump).
     2. Cancel active TTS generator `asyncio.Task` and vLLM streaming HTTP request.
     3. Invoke `RollbackEngine.rollback_on_interrupt()` against `DualHorizonStore`.
     4. Cancel in-flight `ToolExecutor` tasks bound to interrupted turn/superseded intents.

2. **Data Plane (`Plane.DATA`, Priority 1):**
   - Streams inbound 20 ms 16 kHz PCM frames and adaptive 1–2 FPS video frames into Perception (`whisper_streaming.py` / `omni_encoder.py`) and Layer 2 feature extractors (`vad_engine.py`, `prosody_analyzer.py`, `visual_cues.py`, `eou_classifier.py`).
   - Streams outbound 24 kHz TTS PCM chunks stamped with `(turn_id, epoch, word_alignments)` into `audio_ring_buffer.py`.

3. **Playback Feedback Plane (`Plane.FEEDBACK`, Priority 2):**
   - Consumes monotonic playback watermarks `T_played` from the outbound audio sink (`alignment_tracker.py`).
   - Continuously promotes words whose 50% acoustic midpoint has elapsed (`start_ms + 0.5 * (end_ms - start_ms) <= T_played`) from `Speculative Buffer` to `Committed History`.

## 2. Layer Ownership

| Layer | Directory | Core Responsibility |
|---|---|---|
| Layer 1 | `services/agent_core/transport/` | LiveKit WebRTC I/O, O(1) flushable PCM ring buffer, 1–2 FPS video sampler, DataChannel JSON sync |
| Layer 2 | `services/agent_core/arbitrator/` | Silero VAD v5, F0/RMS prosody, MediaPipe facial landmarks, EOU scorer, multimodal decision fusion |
| Layer 3A | `services/agent_core/perception/` | LocalAgreement-2 streaming ASR (`faster-whisper`) and native `Qwen2.5-Omni` frame encoding |
| Layer 3B | `services/agent_core/reasoning/` | Prefix-cached vLLM streaming, pause-triggered speculative prefetch, interrupt-safe tool execution |
| Layer 4 | `services/agent_core/memory/` | Dual-Horizon Store, 50%-word-boundary rollback, Episodic Intent DAG, pre/post-pause reconciler, Redis state |
| Layer 5 | `services/agent_core/synthesis/` | Kokoro-82M / Chatterbox aligned TTS, playback alignment tracker, 6s TTL prosodic recovery |

## 3. Dual-Horizon Memory & Episodic Intent DAG

- **Dual-Horizon Memory** preserves exact symmetry between the user's auditory perception and the LLM's conversation history. Tokens generated but unplayed at interruption are excised cleanly, annotated with `[INTERRUPTED_BY_USER]`, and parked in a 6-second TTL `recovery_cache` for seamless continuation if the caller yields (`"sorry, go ahead"`).
- **Episodic Intent DAG** models multi-clause, self-correcting turns as directed states (`PENDING`, `ACTIVE`, `SUPERSEDED`, `RESOLVED`) with `depends_on` and `superseded_by` links, ensuring mid-turn corrections cancel superseded work while preserving stacked secondary intents.
