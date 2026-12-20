# MYCOM v2.1 Phase 1 Verification Report (TTFA Surgery, Honest Benchmarks & Playwright E2E)

**Verified Workspace:** `c:\Producttolaunch\MYCOM` (`git` base commit: `06ec74a`)  
**Python Environment:** `c:\Producttolaunch\MYCOM\.venv\Scripts\python.exe` (`Python 3.11.9`)  
**Hardware Profile:** `cpu_only` (host Intel iGPU Iris Xe detected via OpenVINO `['CPU', 'GPU']`, locked default to `CPU` with `INFERENCE_NUM_THREADS=2`; `cuda_gpu: False`)

---

## 1. Workstream 1B (Layer 3): Kokoro CPU vs. Intel Iris Xe iGPU Benchmark

Command: `c:\Producttolaunch\MYCOM\.venv\Scripts\python.exe -m benchmarks.kokoro_ttfa_benchmark` (`task-1724`, exit `0`, `2m46s`)

| Configuration | Device | Threads | Cold Compile (ms) | 4-Word P50 / P95 (ms) | 4-Word RTF | 14-Word P50 / P95 (ms) | 14-Word RTF | `pred_dur` Parity | Non-Silent | RAA (10 trials) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CPU (2 P-core threads)** | `CPU` | `2` | `3705.21` | **`1552.28 / 1919.34`** | `1.44x` | `4067.42 / 4523.01` | `1.56x` | `True` | `True` | `100.0%` |
| **CPU (4 threads)** | `CPU` | `4` | `3680.36` | `1757.55 / 1850.28` | `1.34x` | `4081.48 / 4547.54` | `1.54x` | `True` | `True` | `100.0%` |
| **Intel Iris Xe iGPU** | `GPU` | `N/A` | `1946.27` | `13293.94 / 13932.57` | `0.16x` | `38464.54 / 38464.54` | `0.15x` | `True` | `True` | `100.0%` |

**Decision & Selection Rule Outcome:**  
`tts_ov_device="auto"` remains locked to **`CPU` (`INFERENCE_NUM_THREADS=2`)**. Although Intel Iris Xe iGPU passed `pred_dur` parity and `100.0%` RAA, OpenCL dynamic-shape kernel recompilations caused `~13.3–38.5 s` latency per clause (`0.15–0.16x` real-time, and `PERFORMANCE_HINT=LATENCY` stalled compilation `> 90 s`). CPU (`2` threads) achieves `8.7x` lower 4-word P50 latency with zero driver stalls.

---

## 2. Python Test Suite (`pytest`)

Command: `c:\Producttolaunch\MYCOM\.venv\Scripts\python.exe -m pytest -v tests` (`task-1764`, exit `0`, `86.13s`)

- **Result:** **`48 passed, 0 failed, 0 skipped`** (`1` `google.api_core` Python 3.11 EOL `FutureWarning`).
- **New / Key Verified Phase 1 Coverage:**
  - `test_ring_buffer_underrun_tracking_distinguishes_active_vs_eof_drain`: `PASSED`
  - `test_split_streaming_clauses_asymmetric_and_no_dangling_tails`: `PASSED`
  - `test_opener_cache_mid_opener_and_mid_clause1_splice_rollbacks`: `PASSED` (verifies Case A mid-opener rollback with `0` leaked words and Case B mid-dynamic-Clause-1 rollback after full cached opener commit)
  - `test_openvino_multiclause_producer_consumer_zero_underruns`: `PASSED` (`underrun_events == 0` across 4 consecutive OpenVINO clauses)
  - `test_concurrent_user_utterance_atomically_rolls_back_active_turn`: `PASSED`
  - `test_ws_v2_protocol_bot_lifecycle_rollback_dag_and_timers`: `PASSED`

---

## 3. Workstream 1A: Honest Voice-to-Voice Benchmark (`--live-llm --live-tts`)

Command: `c:\Producttolaunch\MYCOM\.venv\Scripts\python.exe -m benchmarks.full_duplex_bench_runner --live-llm --live-tts` (`task-1769`, exit `0`, `2m1s`)

- **Environment Disclosure:**
  - `hardware_profile`: `"cpu_only"`
  - `llm_mode`: `"LOCAL_SSE_LOOPBACK"` (local loopback SSE server; loopback latency is NOT reported as live external GPU vLLM TTFT)
  - `tts_backend`: `"openvino_ir"` (`ov_device_active`: `"CPU"`, `OpenVINO/Kokoro-82M-int8-ov`)

| Metric | Phase 0 Baseline | Phase 1 Final Measured | Gate Threshold | Status |
| :--- | :---: | :---: | :---: | :---: |
| **`cpu_local_gate`** | N/A | `true` | All 9 CPU/accuracy gates | **PASS** |
| **`production_350ms_gate`** | masked as `42.312 ms` | **`false`** (honest CPU limit) | `dynamic_clause1_p95 <= 350ms` | **FAIL (honest CPU limit)** |
| `all_gates_passed` | masked `true` | **`false`** (`cpu_local_gate && production_350ms_gate`) | `true` | **FAIL (GPU needed for <350ms dynamic TTS)** |
| **`text_turnaround_ms` (P50 / P95)** | N/A (blended) | **`8.88 ms / 9.494 ms`** (local loopback) | `p95 <= 300 ms` | **PASS** |
| **`cached_opener_ttfa_ms` (P50 / P95)** | N/A | **`0.074 ms / 0.084 ms`** (`5` samples, `24` clips cached) | `p95 <= 50 ms` | **PASS** |
| **`dynamic_clause1_ttfa_ms` (P50 / P95)** | `1642.08 ms / 1792.88 ms` | **`974.018 ms / 1147.277 ms`** (`6` trials, `-36.0%` P95) | `p95 <= 350 ms` (prod only) | Improved `-36.0%` on CPU |
| **Rollback RAA (`10` live Kokoro trials)** | `100.0%` (`10/10`) | **`100.0%` (`10/10`)** exact & `+/-1` | `>= 96%` | **PASS** |
| **TTS Real-Time Multiple** | `1.85x` | **`2.42x`** (`ttfa_p50=1040.43ms`, `ttfa_p95=1215.95ms`) | `>= 1.5x` | **PASS** |
| **Multi-Clause Underrun Events** | unmeasured | **`0`** | `== 0` | **PASS** |
| **Mean Flush Duration** | `< 0.01 ms` | **`0.0022 ms`** | `<= 15 ms` | **PASS** |
| **Non-Silent Audio Verified** | unverified | **`true`** | `true` | **PASS** |
| **Frantic-Caller FIRR / MCRS / Recovery** | `100% / 100% / true` | **`100.0% (12/12) / 100.0% (5/5) / true`** | `>=90% / >=88% / true` | **PASS** |
| **Barge-In `L_stop` (P50 / P95)** | `< 2 ms` | **`0.5387 ms / 0.6067 ms`** (`25` trials) | `p95 <= 150 ms` | **PASS** |

---

## 4. Workstream 1C: Frontend Checks, Vitest Expansion & Playwright E2E (`web_client/`)

Command:  
`npx tsc --noEmit; npx vitest run; npm run build; $env:PLAYWRIGHT_BROWSERS_PATH="c:\Producttolaunch\MYCOM\.cache\ms-playwright"; $env:CI="true"; npx playwright test --reporter=list` (`task-1759`, exit `0`, `1m12s`)

- **`npx tsc --noEmit`:** `0` errors across `src/`, `playwright.config.ts`, and `e2e/*.spec.ts`.
- **`npx vitest run`:** **`2` test files, `11/11` tests passed (`2.94s`)**:
  - `src/contracts/__tests__/protocolV2.test.ts` (`2/2`)
  - `src/components/__tests__/botInterface.test.tsx` (`9/9` — covering `DuplexTranscript`, `IntentQueuePanel`, `ToolConfirmationModal` approve/reject/expired blocking, `TelemetryDrawer` collapsed/open sparklines + envelopes, `CallControlBar` `control.bot_config_update` Zod validation & post-pause input, and `useAgentTelemetry` replay harness).
- **`npm run build`:** Next.js `14.2.35` production build succeeded cleanly (`/` `199 kB`, First Load JS `286 kB`).
- **`npx playwright test --reporter=list`:** **`6/6` passed (`50.1s`) in real headless Chromium (`chromium-1260`):**
  1. `e2e/live_duplex_call.spec.ts` (`31.8s`, dual-server FastAPI `127.0.0.1:8091` with live OpenVINO Kokoro + Next.js dev server):
     - *Host Port Note:* Because host `node.exe` (`PID 19720`) was already listening on `:3000`, `playwright.config.ts` launches Next.js cleanly on isolated `http://localhost:3100` (`PLAYWRIGHT_WEB_PORT=3100` default) paired with FastAPI on `127.0.0.1:8091`.
     - Verified `/auth/token` `200`, `/audio-duplex-worklet.js` `200`, live `audio.pcm_chunk` frames streaming from Chromium's `AudioWorkletNode`, `?protocol=v2` WS connect (`0` `4401` errors), cached greeting arrival (`GREETING` + `audio.tts_chunk`), mid-sentence barge-in DOM rollback (`rollback-pill` + `line-through` `rolled-back-word`), spoken self-confirmation blocked while `ToolConfirmationModal` opens and completes after `Approve Execution` (`Approved:`), live `TelemetryDrawer` metrics with zero `NaN`/`undefined`, and zero `pageerror` or console `error` events.
  2. `e2e/replay_scenarios.spec.ts` (`5/5` passed in `0.8s–1.5s` each, zero `pageerror` / console errors):
     - `normal_greeting_and_turn` (`GREETING -> LISTENING -> THINKING -> SPEAKING`)
     - `backchannel_nod_bypass` (`BACKCHANNEL_ACK` with zero rollback strikethrough)
     - `pause_override_and_secondary_queue` (`Tuesday` `SUPERSEDED`, `Thursday` `ACTIVE`, `billing error logs` `PENDING`)
     - `hard_barge_in_word_rollback` (`line-through` words + `INTERRUPTED · 3.2ms flush`)
     - `privileged_deploy_confirmation_flow` (`ToolConfirmationModal` + clean approval completion)
