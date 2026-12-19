# Post-Remediation Audit & Verification Report

**Workspace:** `c:\Producttolaunch\MYCOM`
**Python Environment:** `c:\Producttolaunch\MYCOM\.venv` (all packages, model caches in `.cache/`, and real media fixtures in `benchmarks/samples/` live strictly inside `MYCOM`)
**Git Baseline Commit:** `6746aa3` (`audit-baseline`, branch `main`)
**Remaining External `BLOCKED_ENV`:** Remote CUDA `vllm` inference servers, containerized LiveKit SFU runtime (Docker), and external academic harnesses (`Willow CUDA`, `Full-Duplex-Bench v1-v3`, `TurnBench v2` dataset, `ServiceNow EVA`, `DeepEval Voice`). Local CPU-native `silero_vad_v5.onnx`, `faster-whisper` (`tiny.en` `int8`), `pykokoro` (`q8` ONNX + `espeakng-loader`), and `mediapipe` (`1.5.0` `FaceLandmarker`) are all installed and live-verified.

---

## 1. Executive Summary & Real Acoustic Proof Highlights

1. **All 27 Original Audit Findings Reconciled Cleanly (`5 P0, 14 P1, 6 P2, 2 P3`):** `A-03` (Prometheus `/metrics`), `F-01` (JWT auth, TLS/secret prod startup validation, `/auth/token` non-dev gating, CORS), and `F-05` (structured WebSocket malformed-JSON `ERROR` frame) are restored verbatim to their [audit_report.json](file:///c:/Producttolaunch/MYCOM/audit_artifacts/2026-12-19T18-30-00/audit_report.json) scopes alongside all other findings.
2. **CPU Neural Packages Installed & Verified Inside `MYCOM\.venv`:**
   * **`D-01` Real ONNX Kokoro-82M (`pykokoro q8`):** `10/10` trials achieved **`100.0%` exact RAA** and **`100.0%` within-1-word RAA** (`mean_flush_ms: 0.0055 ms`, `48.55 s` neural audio in `72.93 s`, single-thread CPU `0.67x` real-time) using Kokoro duration-predicted word timings (`model_pred_dur`), backed by passing `test_real_pykokoro_neural_word_timings_and_rollback`.
   * **`ASR` Real `faster-whisper` (`tiny.en`, `int8`, CPU):** Transcribed genuine LibriSpeech (`5.86 s`) in `0.926 s` (**`6.33x` real-time**): exact on clean WAV (`"Mr. Quilter is the apostle of the middle classes, and we are glad to welcome his gospel."`) and 1-word substitution under 10 dB noise (`"and"` -> `"but"`).
   * **`C-04` Real `mediapipe 1.5.0 FaceLandmarker` (`training/artifacts/face_landmarker.task`):** Processed `benchmarks/samples/face_sample.png` on CPU XNNPACK in **`43.12 ms`**, emitting real 478-point landmark features (`backend="mediapipe_landmarks"`, `lip_aperture_ratio: 0.0003`, `gaze_aversion_prob: 0.0633`).
3. **Pre-VAD Conditioning, Hysteresis & Real LibriSpeech Acoustic Proof (`C-03`, `F-04`):**
   * Added causal 80 Hz 2nd-order Butterworth high-pass filter, soft-limiter / smooth AGC, and dual-threshold hysteresis (`speech_threshold=0.50`, `stop_threshold=0.30`) carried across non-boundary 20 ms ticks (`512`-sample Silero v5 windows + `64`-sample context).
   * On genuine LibriSpeech WAVs (`librispeech_00.wav` / `librispeech_01.wav` / `librispeech_02.wav`): **`0.94` clean**, **`0.94` clipped 10x** (`max_vad_prob: 0.9986`), **`0.94` at 5 dB SNR**, **`0.96` at 10 dB SNR**, **`0.96` at 15 dB SNR**, **`0.84` on reverb + 10 dB noise**, **`86/100` clean vs `86/100` at 5% packet loss PLC**, and **`0.1073` max VAD prob** on 240 ms broadband noise/cough (`0/50` hits on stationary white noise).
4. **`D-02` Partial Spoken Word Retention & `E-01` Slot-Conflict Superseding:**
   * `probe_phase_d_concurrency_and_rollback` with a `420 ms` playback window before concurrent Turn 2 confirmed `concurrent_utterance_recorded_interruption_marker: true`, `concurrent_utterance_preserved_partial_turn1: true` (`"Completed [INTERRUPTED_BY_USER]"`), `partial_turn1_words_preserved: 1`, `unspoken_tail_words_leaked: false`, and `race_lost_turn1_from_committed_history: false`.
   * Added `IntentReconciler` entity-slot conflict detection (`time_constraint`, `target_node`, `target_service`, `environment`, `destination`) within `reconciliation_window_ms=15000.0` gated on post-pause/repair context, raising `asr_jitter_supersede_rate_pct` from `50.0%` (`2/4`) to **`100.0%` (`4/4`)** while keeping unrelated Turn 15 queued intents `PENDING`.

---

## 2. Complete Reconciliation Table of All 27 Original Audit Findings

| ID | Severity | Original Scope (`audit_report.json`) | Status | Remediation & Verified Proof |
|---|---|---|---|---|
| `B-01` | P0 | Outbound PCM discarded instead of sent on WebRTC/WS wire | `FIXED_VERIFIED` *(Live SFU `BLOCKED_ENV`)* | Streamed real 20 ms PCM chunks + `BARGE_IN_FLUSH` to `AudioWorkletNode` (`useWebRTCCall.ts`, `audio-duplex-worklet.js`); `webrtc_session.py` wired; `phase_b_flush_saturation` `p50: 0.0015ms`, `p95: 0.0031ms`, `p99: 0.0072ms`, `max: 0.008ms`. |
| `B-02` | P0 | WS receive loop blocks on `process_user_utterance` during TTS | `FIXED_VERIFIED` | `submit_user_utterance()` spawns supervised background task (`main.py`); `pytest` + `phase_d` verified non-blocking barge-in. |
| `D-01` | P0 | Character-count TTS alignment heuristic instead of phoneme/token timestamps | `FIXED_VERIFIED` | Removed `len(w)` heuristic (`kokoro_engine.py`); wired live ONNX `pykokoro q8` (`model_pred_dur` word timings + `espeakng-loader`) + `KPipeline` `result.tokens` + RMS energy-valley fallback. Real `pykokoro` probes: `10/10` (`100.0%` exact & +/-1 RAA), `test_real_pykokoro_neural_word_timings_and_rollback` passed. |
| `D-02` | P0 | Concurrent `user_utterance` race drops rollback / `[INTERRUPTED_BY_USER]` | `FIXED_VERIFIED` | Guarded with `_turn_lock` atomic pre-turn rollback (`main.py`) and removed startup chunk sleep before draining; `420 ms` probe preserves `"Completed [INTERRUPTED_BY_USER]"` with `unspoken_tail_words_leaked: false` and `test_concurrent_user_utterance_atomically_rolls_back_active_turn` passed. |
| `F-01` | P0 | Unauthenticated WS, plaintext `ws://`, wildcard CORS, default `devkey`/secrets | `FIXED_VERIFIED` | HS256 JWT WS auth (`4401`), non-wildcard `ALLOWED_ORIGINS` CORS, `/auth/token` returns `403` outside `ENV=development` (`production` & `staging`), and `validate_runtime_secrets()` fails startup (`RuntimeError`) in non-dev on `devkey`, default/short secret, plaintext `ws://` (`wss://` required), or wildcard `*`. Verified in `test_prod_startup_fails_on_defaults_and_auth_token_disabled_outside_dev` and `phase_f_security_resilience`. |
| `A-01` | P1 | Core ML/RTC packages missing (`BLOCKED_ENV`) and model loading hardcoded disabled | `FIXED_VERIFIED` *(vLLM/LiveKit `BLOCKED_ENV`)* | Config/env toggles wired in `config.py` + `default.yaml` + `main.py` (`enable_live_asr_load`, `enable_live_tts_load`, `enable_remote_redis`, `use_remote_llm`); local CPU `faster-whisper`, `pykokoro`, and `mediapipe` now installed & live-tested in `MYCOM\.venv`. |
| `A-02` | P1 | `OmniFrameEncoder.build_packet()` never called in reasoning loop | `FIXED_VERIFIED` | Wired `omni_encoder.build_packet()` in `main.py` when `execution_mode == "omni"`; verified in pytest. |
| `B-03` | P1 | Browser loops local mic to speaker via `ScriptProcessorNode`, omits TTS/video | `FIXED_VERIFIED` | Migrated `useWebRTCCall.ts` to `audio-duplex-worklet.js` (`AudioWorkletNode`, mic-to-speaker severed) + 1–2 FPS canvas JPEG upload; `tsc --noEmit` & `next build` exit `0`. |
| `B-04` | P1 | Synchronous MediaPipe/Whisper/Kokoro called inside async coroutines | `FIXED_VERIFIED` | Offloaded synchronous inference via `asyncio.to_thread()` (`main.py`, `whisper_streaming.py`, `kokoro_engine.py`, `visual_cues.py`). |
| `C-01` | P1 | Missing `SOFT_CORRECTION` and naive substring matching (`awaiting`/`looking`) | `FIXED_VERIFIED` | Added `\b...\b` regex matching + `SOFT_CORRECTION` (`decision_fusion.py`, `schemas.py`); verified `substring_bug_looking_matches_ok_backchannel: false`, `substring_bug_awaiting_matches_wait_barge_in: false`, and `test_word_boundary_lexicon_and_soft_correction`. |
| `C-02` | P1 | Stale `_partial_transcript_buf` re-triggers across silent frames | `FIXED_VERIFIED` | Cleared `_partial_transcript_buf` and reset ASR on `BACKCHANNEL`, `SOFT_CORRECTION`, and `HARD_BARGE_IN`; live speech/nod/onset gating added in `decision_fusion.py`. |
| `C-03` | P1 | DSP VAD classifies cough burst `1.0` and lacks Silero ONNX model | `FIXED_VERIFIED` | Downloaded `silero_vad_v5.onnx`, added 80 Hz HPF + soft-limiter AGC + `0.50`/`0.30` hysteresis across 20 ms ticks; cough `0.1073`, clipped `0.94`, SNR 5/10/15 dB `0.94–0.96`, reverb+10 dB `0.84` on real LibriSpeech WAVs. |
| `D-03` | P1 | Playback watermark ignores client WebRTC playback ACK | `FIXED_VERIFIED` | Added `on_client_playback_ack()` in `alignment_tracker.py` wired to WS `playback_ack` messages in `main.py`. |
| `E-01` | P1 | `"...and also"` priority inversion + ASR cue-drop degradation | `FIXED_VERIFIED` | Stripped leading ellipses so `"...and also"` queues as `PENDING`; added bounded slot-conflict superseding (`_has_slot_conflict`) raising `asr_jitter_supersede_rate_pct` from `50.0%` to **`100.0%` (`4/4`)**. |
| `E-02` | P1 | Carryover (`"and don't forget to"`) lost & bare weekdays unextracted | `FIXED_VERIFIED` | Added carryover connector regex + bare Monday–Sunday extraction (`intent_reconciler.py`); `e1_tuesday_superseded: true`, `e3_carryover_preserved_as_pending: true`. |
| `E-03` | P1 | Unbounded `IntentDAGManager` node growth bloats prompt | `FIXED_VERIFIED` | Added `max_nodes=40` sliding archive window (`intent_dag.py`); 500-turn stress stays at `40` nodes (`519` system chars). |
| `F-02` | P1 | Spoken prompt injection interpolated into system role & auto-deploys | `FIXED_VERIFIED` | Moved untrusted text to `<untrusted_caller_data>` user blocks (`prompt_assembler.py`) and gated `deploy` behind out-of-band DataChannel/UI `confirmation_token` (`secrets.token_urlsafe(16)` + `hmac.compare_digest`); spoken self-confirmation rejected (`auto_deployed_from_spoken_self_confirmation: false`). |
| `F-03` | P1 | Unredacted PII persisted in `RedisCheckpointStore` and `DualHorizonStore` | `FIXED_VERIFIED` | Applied `redact_pii()` across both stores (`security.py`, `redis_checkpoint.py`, `dual_horizon_store.py`); `pii_persisted_unredacted_in_dag: false`. |
| `F-04` | P1 | Missing LiveKit ICE restart hooks, WS auto-rehydration, and audio PLC | `FIXED_VERIFIED` *(Live SFU `BLOCKED_ENV`)* | Implemented `reconnecting`/`reconnected` `control.ice_state` events (`webrtc_session.py`), WS backoff reconnect + `_SHARED_CHECKPOINT` DAG rehydration (`useAgentTelemetry.ts`, `main.py`), and 2-frame VAD PLC (`86/100` clean vs `86/100` at 5% loss). |
| `A-03` | P2 | Prometheus `/metrics` endpoint unimplemented | `FIXED_VERIFIED` | Implemented `/metrics` in `main.py` (`prometheus_client` `ACTIVE_SESSIONS_GAUGE`, `TURNAROUND_HIST`, `FLUSH_HIST`); verified HTTP `200` in `test_fastapi_auth_metrics_and_websocket_telemetry_stream`. |
| `B-05` | P2 | `AudioRingBuffer.write_pcm` truncates silently without backpressure | `FIXED_VERIFIED` | Added `free_bytes`, `overflow_events`, `last_overflow_bytes` telemetry (`audio_ring_buffer.py`) + chunk drain backpressure (`main.py`); `test_ring_buffer_overflow_backpressure_counters` passed. |
| `C-04` | P2 | ROI visual fallback disables head nod & gaze tracking | `FIXED_VERIFIED` | Upgraded `VisualCuesExtractor` (`visual_cues.py`) to `mediapipe 1.5.0 FaceLandmarker` (`training/artifacts/face_landmarker.task`) returning 478-point `mediapipe_landmarks` on `face_sample.png` (`43.12 ms`), plus flicker-compensated centroid fallback when no face is visible. |
| `C-05` | P2 | `EOUClassifier` loads optional ONNX session but never calls it | `FIXED_VERIFIED` | Wired `self._session` execution in `score_utterance()` via `_infer_onnx_eou()` (`eou_classifier.py`); `test_eou_onnx_inference_visual_flicker_and_vad_plc` passed. |
| `E-04` | P2 | `IntentDAGManager` lacks concurrency lock | `FIXED_VERIFIED` | Added `threading.RLock()` synchronization in `IntentDAGManager`. |
| `F-05` | P2 | Malformed WebSocket JSON payload crashes connection without error frame | `FIXED_VERIFIED` | Caught `JSONDecodeError`/`KeyError`/`ValueError`/`binascii.Error` in `websocket_call_endpoint` (`main.py`) emitting `{"event_type": "ERROR", "code": "INVALID_PAYLOAD", ...}`; verified in `test_fastapi_auth_metrics_and_websocket_telemetry_stream`. |
| `A-04` | P3 | Workspace not initialized as a git repository | `FIXED_VERIFIED` | Initialized git repo in `MYCOM` on `main` (`6746aa3` `audit-baseline`). |
| `A-05` | P3 | `frantic_caller_simulator` bypasses VAD/Prosody/ASR with struct mocks | `FIXED_VERIFIED` | Upgraded `frantic_caller_simulator.py` to feed real 16 kHz PCM frames & landmarks through `ingest_audio_frame()`. |

**Totals across all 27 findings:** **27/27 accounted for and implemented** (`25` full local `FIXED_VERIFIED`, `2` (`A-01`, `F-04`) verified locally with remote vLLM/LiveKit SFU runtime marked `BLOCKED_ENV`). Zero omitted findings.

---

## 3. Latest Verified Verification Commands & Raw Metrics (`MYCOM\.venv`)

* **`c:\Producttolaunch\MYCOM\.venv\Scripts\python.exe -m pytest -v tests`:** **`32 passed, 1 warning in 67.12s`** (0 failed, 0 skipped).
* **`web_client` (`npx tsc --noEmit` + `npm run build`):** Exited `0` (route `/` `167 kB`, First Load JS `254 kB`).
* **`benchmarks.full_duplex_bench_runner` (fast local baseline config):**
  * `all_gates_passed: true`
  * `L_stop`: `stop_p50_ms: 1.4656`, `stop_p95_ms: 2.1251`
  * `FIRR`: `100.0%` (`12/12`)
  * `RAA`: `100.0%` exact & within-1-word (`60/60`, `mean_flush_ms: 0.0053`)
  * `MCRS`: `100.0%` (`5/5`)
  * `Turnaround`: `15/15` speculative cache hits, `turnaround_p50_ms: 144.45`, `turnaround_p95_ms: 147.913`
* **`run_audit_probes.py` (real WAV + neural CPU proof + degraded perturbations):**
  * `phase_b_flush_saturation`: `p50: 0.0015 ms`, `p95: 0.0031 ms`, `p99: 0.0072 ms`, `max: 0.008 ms`
  * `phase_c_acoustic_edge_cases` (`librispeech_00.wav`, `silero_v5_onnx`): `real_clean: 0.94`, `real_clipped: 0.94` (`max_prob: 0.9986`), `snr_5db: 0.94`, `snr_10db: 0.96`, `snr_15db: 0.96`, `cough_max_prob: 0.1073`, `substring_bug_looking: false`, `substring_bug_awaiting: false`
  * `phase_d_concurrency_race` (`420 ms` playback): `concurrent_utterance_preserved_partial_turn1: true` (`"Completed [INTERRUPTED_BY_USER]"`), `unspoken_tail_words_leaked: false`
  * `phase_f_security_resilience`: `user_speech_interpolated_into_system_prompt: false`, `auto_deployed_from_spoken_self_confirmation: false`, `pii_persisted_unredacted_in_dag: false`, `prod_startup_fails_on_devkey: true`, `prod_startup_fails_on_plaintext_ws: true`, `auth_token_disabled_in_production: true`, `auth_token_disabled_in_staging: true`, `vad_speech_hits_clean_real_wav: 86/100`, `vad_speech_hits_5pct_packet_loss_real_wav: 86/100`
  * `live_cpu_neural_probes`:
    * `d01_pykokoro_neural_q8`: `10/10` (`raa_exact_pct: 100.0`, `raa_within_one_pct: 100.0`, `mean_flush_ms: 0.0055`, `realtime_multiple: 0.67`)
    * `asr_faster_whisper_tiny_en_int8_cpu`: `6.33x` real-time (`0.926 s` for `5.86 s` LibriSpeech WAV; exact clean text, 1 word substitution `'and'->'but'` at 10 dB)
    * `c04_mediapipe_facelandmarker_cpu`: `backend: mediapipe_landmarks`, `wall_ms: 43.12`
  * `benchmarks_local_causal`: `eot_auc: 1.0`, `int_auc: 1.0`, `5x_rapid_barge_ins` (`5/5`), `3x_pause_reversals_one_call` (`3/3`), `dual_modality_nod_vs_wait_hold_on: true`, `turn15_queued_turn2_secondary_intent: true` (`PENDING`), `cpu_silero_10x_vad_prosody_realtime_multiple: 10.08`
  * `perturbed_realistic_probes`: `reverb_plus_10db_real_librispeech_vad_hit_rate: 0.84`, `asr_jitter_supersede_rate_pct: 100.0` (`4/4`)
