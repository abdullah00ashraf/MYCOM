# Prioritized Engineering Remediation Plan (P0 -> P3)

**Target Codebase:** `c:\Producttolaunch\MYCOM`  
**Audit Baseline:** `audit_artifacts/2026-12-19T18-30-00/audit_report.md`

> Per RoE-3, zero source files were patched during this audit. Execute the tasks below in strict priority order during a dedicated Remediation Phase.

---

## P0 — Release Blockers

1. **Fix `B-01`: Stream Real Outbound PCM Frames Over LiveKit RTC & WebSocket**
   - **Target Files:** `services/agent_core/main.py:452-466`, `services/agent_core/transport/webrtc_session.py:53,67-84`, `web_client/src/hooks/useWebRTCCall.ts`
   - **Fix:** Spawn a real outbound drain task in `WebRTCSession` (`_outbound_task`) that reads 20 ms PCM frames from `AudioRingBuffer` and pushes them to `rtc.AudioSource.capture_frame()` (LiveKit) or binary/base64 `AGENT_AUDIO_CHUNK` frames on registered DataChannel/WS sinks, sending an immediate `BARGE_IN_FLUSH` frame to reset the browser `AudioWorklet` jitter buffer on flush.
   - **Verification:** `pytest tests/integration/test_end_to_end_call_loop.py -k websocket` asserting non-empty `AGENT_AUDIO_CHUNK` emission followed by `BARGE_IN_FLUSH` drop.

2. **Fix `B-02`: Decouple WebSocket Receive Loop from `process_user_utterance` Execution**
   - **Target File:** `services/agent_core/main.py:556-572`
   - **Fix:** Dispatch `user_utterance` and TTS generation into supervised background tasks (`background_tts=True`) so `websocket.receive_text()` stays continuously non-blocking and processes inbound `audio_frame` / `simulate_barge_in` messages immediately during agent speech.
   - **Verification:** Send `user_utterance` over `/ws/call/{session_id}` followed 60 ms later by `audio_frame` (`wait stop`), asserting immediate barge-in interruption while TTS is active.

3. **Fix `D-01`: Replace Character-Count TTS Word Alignment Heuristic with True Phoneme/Token Timestamps**
   - **Target Files:** `services/agent_core/synthesis/kokoro_engine.py:114-166`, `services/agent_core/synthesis/chatterbox_engine.py:20-39`
   - **Fix:** Extract phoneme/word duration metadata directly from Kokoro (`KPipeline` phoneme duration tokens / Misaki G2P timings) or forced-alignment timestamps rather than `len(w)` character-count weighting; remove synthetic formant generation from production execution modes when TTS model loading is requested.
   - **Verification:** Run `python -m benchmarks.rollback_accuracy_eval` with real Kokoro acoustic output verifying word-boundary alignment against forced alignment (`RAA = 100%`).

4. **Fix `D-02`: Enforce Transactional Rollback Before Preempting an Active Turn on Concurrent `user_utterance`**
   - **Target File:** `services/agent_core/main.py:290-375`
   - **Fix:** At entry to `process_user_utterance()`, if `self.agent_state == AgentSpeechState.SPEAKING` or `self._active_generation_task` is active, atomically invoke `await self.handle_hard_barge_in()` before starting the new user turn so partial Turn 1 tokens and `[INTERRUPTED_BY_USER]` are never lost.
   - **Verification:** Re-run `probe_phase_d_concurrency_and_rollback` and promote into `tests/integration/test_end_to_end_call_loop.py`.

5. **Fix `F-01`: Require JWT/Token Auth, TLS (`wss://`), Restricted CORS & Mandatory Secret Configuration**
   - **Target Files:** `services/agent_core/main.py:525-531,546-550`, `services/agent_core/config.py:35-36`, `infra/livekit.yaml:21`
   - **Fix:** Enforce explicit CORS allowlists via `ALLOWED_ORIGINS`, require signed LiveKit/JWT bearer tokens on `/ws/call/{session_id}` with `exp` validation, fail startup if default `"devkey"` / `"secret_replace_in_prod"` credentials are active in non-dev mode, and terminate TLS (`wss://`) via reverse proxy.
   - **Verification:** Automated FastAPI test rejecting unauthenticated `/ws/call/{session_id}` with HTTP `401`/`403` and expired tokens.

---

## P1 — High Severity

6. **Fix `A-01` & `A-02`: Environment-Controlled Model Loading & Wire `OmniFrameEncoder` to Multimodal Endpoint**
   - **Target Files:** `services/agent_core/main.py:55-56,113,151`, `services/agent_core/reasoning/llm_client.py`
   - **Fix:** Drive `load_model`, `load_pipeline`, `use_remote_llm`, and `use_remote_redis` from `AgentConfig`; when `execution_mode == "omni"`, pass `self.omni_encoder.build_packet()` audio/JPEG payload to `Qwen2.5-Omni` / `MiniCPM-o`.

7. **Fix `B-03` & `B-04`: Migrate Browser Client to `AudioWorkletNode`, Send 1–2 FPS Video, and Offload Sync Inference**
   - **Target Files:** `web_client/src/hooks/useWebRTCCall.ts:116-140`, `services/agent_core/arbitrator/visual_cues.py:145`, `services/agent_core/perception/whisper_streaming.py:92`
   - **Fix:** Replace `ScriptProcessorNode` with `AudioWorkletNode` capture + flushable playback buffer, disconnect local mic from `ctx.destination`, send throttled canvas JPEG frames, and wrap synchronous ML calls in `asyncio.to_thread()`.

8. **Fix `C-01`, `C-02` & `C-03`: Word-Boundary Regex Lexicon, `SOFT_CORRECTION` State, Cough Filtering & Silero ONNX**
   - **Target Files:** `services/agent_core/schemas.py:19-24`, `services/agent_core/arbitrator/decision_fusion.py:153-199`, `services/agent_core/main.py:276-306`, `services/agent_core/arbitrator/vad_engine.py:102-133`
   - **Fix:** Use `\b...\b` regex matching for stop/backchannel lexicons, add `SOFT_CORRECTION` state, clear `_partial_transcript_buf` on `BACKCHANNEL` consumption, gate broadband non-harmonic bursts (`spectral_flatness` check) in DSP fallback, and bundle/fetch verified `silero_vad_v5.onnx`.

9. **Fix `D-03`: Support Client WebRTC Playback ACK Watermarks**
   - **Target Files:** `services/agent_core/synthesis/alignment_tracker.py`, `services/agent_core/main.py:556`
   - **Fix:** Accept client `playback_ack_ms` over DataChannel/WS to calibrate `played_audio_ms` dynamically instead of relying solely on server ring-buffer pop timing.

10. **Fix `E-01`, `E-02` & `E-03`: Fix `"...and also"` Priority Inversion, Carryover Splitting, Weekday Entities & DAG Compaction**
    - **Target Files:** `services/agent_core/memory/intent_reconciler.py:36-39,78-84,274-299`, `services/agent_core/memory/intent_dag.py:16-18`
    - **Fix:** Strip leading ellipses before checking stacking connectors so `"...and also ..."` always executes `APPEND_QUEUE` (`PENDING`) rather than usurping `ACTIVE`; add `"and don't forget to"` / `"and remind me to"` to `_STACK_SPLIT_PATTERN`; extract bare weekdays (`Monday`..`Sunday`); prune/archive `RESOLVED` & old `SUPERSEDED` nodes beyond a sliding window (`max_nodes=40`).

11. **Fix `F-02`, `F-03` & `F-04`: Isolate User Text from System Prompt, Require Tool Confirmation, Scrub PII & Add ICE/WS Reconnect**
    - **Target Files:** `services/agent_core/reasoning/prompt_assembler.py:23-51`, `services/agent_core/main.py:330-338`, `services/agent_core/memory/redis_checkpoint.py`, `web_client/src/hooks/useAgentTelemetry.ts`
    - **Fix:** Move untrusted DAG utterance spans out of `role="system"` into structured XML-delimited `user`/context blocks, gate side-effect tools (`deploy`) behind explicit verification, redact emails/SSNs/phones/tokens before checkpoint persistence, and implement exponential-backoff WS reconnect + LiveKit `Reconnected` state resync.

---

## P2 / P3 — Medium & Low

12. **Implement Prometheus `/metrics` Endpoint (`A-03`)** exposing `turnaround_ms`, `flush_ms`, `active_sessions`, and `dag_nodes` (`services/agent_core/main.py`).
13. **Wire `EOUClassifier._session` (`C-05`)** when an ONNX EOU model is configured (`services/agent_core/arbitrator/eou_classifier.py`).
14. **Add `asyncio.Lock` to `IntentDAGManager` (`E-04`)** and structured error JSON handling in `websocket_call_endpoint` (`F-05`).
15. **Upgrade `benchmarks/frantic_caller_simulator.py` (`A-05`)** to stream 16 kHz PCM waveforms end-to-end through `CallingAgentSession.ingest_audio_frame()` instead of constructing synthetic `VADFrameResult` structs, and initialize `git` in `MYCOM` (`A-04`).
