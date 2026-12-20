# MYCOM v2 Autonomous Calling Bot & Live Interface — Verification Report

**Date:** 2026-12-20 (Verified at 2026-12-20T13:57:45Z)
**Repository:** `c:\Producttolaunch\MYCOM`
**Git Baseline & Track Commits (`main`):**
- `da61101` — `milestone/wave4-local-neural-pass: verified Wave 1-4 audit closure and local CPU neural proof`
- `7e756b5` — `track0: freeze duplex_protocol_v2 contract with Pydantic and Zod parity`
- `e419571` — `track1: add autonomous bot FSM, personas, streaming sanitizer, and timers`
- `03fba0b` — `track2: upgrade OpenVINO Kokoro pred_dur, MediaPipe VIDEO, pooled SSE, and WS v2`
- `5622b70` — `track3: build live v2 WebRTC calling console, AnalyserNode orb, and Zod simulator`

---

## 1. Host Hardware & Runtime Environment

| Component | Measured Value |
| :--- | :--- |
| CPU | `12th Gen Intel(R) Core(TM) i5-1235U` (10 cores / 12 logical processors) |
| CUDA GPU | `False` (CPU-only workstation) |
| Isolated Venv (`MYCOM\.venv`) | Python 3.11.9; `onnxruntime-directml==1.24.4` (`['DmlExecutionProvider', 'CPUExecutionProvider']`), `openvino==2026.5.1-23908-ab249a03430-releases/2026/5.1`, `mediapipe==1.5.0`, `faster-whisper`, `pykokoro` |
| System Python Site-Packages | Unmodified (`['AzureExecutionProvider', 'CPUExecutionProvider']`) |
| Model Cache Locality | All downloaded weights stored strictly inside `MYCOM\.cache\openvino_kokoro\`, `MYCOM\.cache\pykokoro\`, `MYCOM\.cache\whisper\`, and `MYCOM\training\artifacts\` |

---

## 2. Track 2 Runtime Upgrade & Accelerator Evaluation

### 2.1 Neural TTS Benchmark (D-01 Word-Duration Alignment Preservation)
1. **`DmlExecutionProvider` (`onnxruntime-directml` via `pykokoro`):** Empirically probed on Kokoro-82M inside `MYCOM\.venv`; failed during graph execution on Kokoro 1D `ConvTranspose` (`80070057 The parameter is incorrect`). `CPUExecutionProvider` remains intact for Silero VAD v5 and `EOUClassifier`.
2. **`pykokoro` CPU Thread Scaling:** 2-thread P-core pinning peaked at `1.47x` real-time (`4` threads: `1.16x`, `6` threads: `0.96x`, `8` threads: `0.75x`).
3. **`OpenVINO/Kokoro-82M-int8-ov` (`openvino_ir` with `PERFORMANCE_HINT=LATENCY`, `INFERENCE_NUM_THREADS=2`):**
   - Preserves native tensor `pred_dur` (`phonemes` output tensor): verified `sum(pred_dur) * 600 == wav_samples` (exact to 1 sample across clauses), mapped cleanly via `PreparedG2PAdapter` `G2PAlignmentToken` spans to whitespace words with zero character-heuristic regression.
   - Selected as default `KokoroEngine` accelerator (`accelerator="auto"`, fallback `pykokoro cpu_mt`).
   - **Final Uncontended Rollback & RTF Measurement (`full_duplex_bench_runner --live-llm --live-tts --tts-trials 10`):**
     - `backend`: `"openvino_ir"`
     - `exact_matches`: `10 / 10` (`raa_exact_pct`: **`100.0%`**, `raa_within_one_pct`: **`100.0%`**)
     - `realtime_multiple`: **`1.85x`** (`1.79x` isolated under concurrent Next.js build; clears `>= 1.5x` RT CPU target)
     - `ttfa_p50_ms`: **`1642.08 ms`**, `ttfa_p95_ms`: **`1792.88 ms`** *(Honest CPU dynamic neural synthesis latency on 2 P-cores; sub-300ms neural TTS TTFA without cached greetings remains `HARDWARE_LIMITED_CPU` on CPU-only hardware.)*
     - `mean_flush_ms`: **`0.0035 ms`**

### 2.2 MediaPipe `RunningMode.VIDEO`, Intent DAG E-01, and Pooled SSE Loopback
- **Visual Cues ([visual_cues.py](file:///c:/Producttolaunch/MYCOM/services/agent_core/arbitrator/visual_cues.py)):** Upgraded to `FaceLandmarker` `RunningMode.VIDEO` with ARKit blendshapes (`output_face_blendshapes=True`), 4x4 transformation matrix pitch nod tracking (`output_facial_transformation_matrixes=True`), and monotonic frame timestamp dropping (`dropped_out_of_order_frames`), verified across 10 sequential frames + out-of-order rejection in `test_mediapipe_video_mode_blendshapes_and_monotonic_guard`.
- **Intent DAG (`E-01`):** `_has_slot_conflict()` rejects slot-conflict superseding when prior intents have already reached `RESOLVED` status (`test_resolved_turn_never_superseded_within_reconciliation_window`).
- **Live SSE Streaming & Connection Pooling (`LOCAL_SSE_LOOPBACK`):**
  - Eliminated a measured `268–748 ms` Windows per-request `httpx.AsyncClient()` teardown/cert-load stall in [intent_reconciler.py](file:///c:/Producttolaunch/MYCOM/services/agent_core/memory/intent_reconciler.py) and [llm_client.py](file:///c:/Producttolaunch/MYCOM/services/agent_core/reasoning/llm_client.py) via persistent keep-alive client pools cleanly closed in `CallingAgentSession.close()`.
  - `test_live_sse_loopback_streaming_and_15ms_cancel` verifies incremental SSE token arrival and `<= 15.0 ms` `cancel_event` HTTP stream closure against an in-process HTTP SSE server (`LOCAL_SSE_LOOPBACK`). Live external GPU vLLM inference remains `ENV_GATED` on this CPU host and is configurable via `VLLM_BASE_URL` and `USE_REMOTE_LLM=true`.

---

## 3. Automated Test & Build Verification Ledger

### 3.1 Python Backend & Protocol Test Suite (`pytest -v tests`)
- **Command:** `c:\Producttolaunch\MYCOM\.venv\Scripts\python.exe -m pytest -v tests` (run post-commit `5622b70`)
- **Result:** **`44 passed, 0 failed, 0 skipped`** in `50.38s`
- **Coverage:**
  - Track 0: Pydantic schema validation against `contracts/duplex_protocol_v2.json` (`test_protocol_v2_parity.py`, 2 tests)
  - Track 1: Persona registry, sensitivity thresholds, incremental `StreamingSpeechSanitizer`, `BotStateMachine`, `DualHorizonStore.last_dropped_suffix` recovery, and `ProactiveTimers` cancellation on `close()` (`test_bot_layer.py`, 5 tests)
  - Track 2: `AudioRingBuffer` (`4 tests`), `DecisionFusion` / Silero VAD / MediaPipe `VIDEO` / Whisper (`9 tests`), `IntentDAGManager` / `RESOLVED` protection (`7 tests`), `RollbackEngine` / `pykokoro` / `openvino_ir` `pred_dur` (`7 tests`)
  - End-to-End Integration: Legacy `v1` tests, security secret/origin guards, `?protocol=v2` WebSocket bot lifecycle + barge-in rollback + `PENDING` auto-advance + out-of-band confirmation, and `LOCAL_SSE_LOOPBACK` `<= 15 ms` cancel (`10 tests`)

### 3.2 Full-Duplex-Bench (`LOCAL_SSE_LOOPBACK` + `openvino_ir`)
- **Command:** `c:\Producttolaunch\MYCOM\.venv\Scripts\python.exe -m benchmarks.full_duplex_bench_runner --live-llm --live-tts --tts-trials 10`
- **Artifacts:** [`fdb_report.json`](file:///c:/Producttolaunch/MYCOM/benchmarks/reports/fdb_report.json), [`fdb_report.html`](file:///c:/Producttolaunch/MYCOM/benchmarks/reports/fdb_report.html)
- **Result:** **`all_gates_passed: true`**

| Metric Gate | Target | Measured Reality | Status |
| :--- | :--- | :--- | :--- |
| `L_stop_p95_le_150ms` | `<= 150.0 ms` | P50 `0.5541 ms` / P95 `1.1015 ms` | **PASS** |
| `FIRR_ge_90pct` | `>= 90.0%` | `100.0%` (`12/12`) | **PASS** |
| `RAA_ge_96pct` | `>= 96.0%` | Exact `100.0%` (`10/10`, `openvino_ir`) | **PASS** |
| `MCRS_ge_88pct` | `>= 88.0%` | `100.0%` (`5/5`) | **PASS** |
| `E2E_turnaround_p95_le_300ms` | `<= 300.0 ms` | P50 `38.77 ms` / P95 `42.312 ms` (`LOCAL_SSE_LOOPBACK`, uncached) | **PASS** |
| `recovery_6s_ttl_passed` | `true` | `true` | **PASS** |

### 3.3 Live Server TCP Smoke Test (`uvicorn` + WebSocket `?protocol=v2` + OpenVINO TTS)
- **Command:** Live `uvicorn services.agent_core.main:app --host 127.0.0.1 --port 8089` (`ENV=development`, `ENABLE_LIVE_TTS_LOAD=true`, `TTS_ACCELERATOR=openvino_ir`) driven over TCP WebSocket by [`fdb_v2_ws_adapter.py`](file:///c:/Producttolaunch/MYCOM/benchmarks/fdb_v2_ws_adapter.py)
- **Observed Traces:**
  - `GET /health` -> `200 OK` (`status="ok"`, `video_arbitration=true`)
  - Turn 0 (`Book it for Tuesday`) -> `["THINKING", "SPEAKING", "LISTENING"]`
  - Turn 1 (`actually make it Thursday, and also pull billing error logs`, `is_post_pause=true`) -> `["THINKING", "SPEAKING", "SPEAKING", "LISTENING"]` (post-pause override + promoted `PENDING` continuation turn)
  - Turn 2 (`Check server alpha utilization across every node right now`, `barge_in_after_ms=2000.0`) -> `["THINKING", "SPEAKING", "RECOVERING_BARGE_IN"]`, `rollback_applied=true`, `flush_ms=0.009`, `committed_text="[INTERRUPTED_BY_USER]"`, `dropped_text="Executing your active request:"`

### 3.4 Track 3 Next.js UI & TypeScript Contract Checks (`web_client`)
- **TypeScript (`npx tsc --noEmit`):** Exit `0` (zero errors)
- **Vitest (`npx vitest run`):** `2 passed (2)` test files, **`6 passed (6)`** tests ([`protocolV2.test.ts`](file:///c:/Producttolaunch/MYCOM/web_client/src/contracts/__tests__/protocolV2.test.ts), [`botInterface.test.tsx`](file:///c:/Producttolaunch/MYCOM/web_client/src/components/__tests__/botInterface.test.tsx))
- **Production Build (`npm run build`):** Exit `0` (Route `/` `199 kB`, First Load JS `286 kB`, static prerender `4/4` pages)
- **Web Audio & Parity Highlights:** Local 60 FPS orb RMS driven by `AnalyserNode` (mic + bot playback nodes), AudioWorklet barge-in epoch fencing, Zod schema parity against `contracts/duplex_protocol_v2.json`, and 5 interactive replay scenarios in [`contractReplaySimulator.ts`](file:///c:/Producttolaunch/MYCOM/web_client/src/lib/contractReplaySimulator.ts).
