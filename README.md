# MYCOM — Full-Duplex Multimodal Real-Time Calling Agent

Real-time bidirectional voice (`16 kHz` inbound / `24 kHz` outbound PCM) and adaptive video (`1–2 FPS`) calling agent implementing a **Speculative State-Graph with Dual-Horizon Memory, Word-Aligned TTS Rollback, and an Episodic Intent DAG**.

- **Backend Runtime:** FastAPI + WebSocket (`?protocol=v2` contract & legacy `v1` compatibility), Three-Plane `EventBus`, Silero VAD v5 ONNX, MediaPipe `FaceLandmarker` (`RunningMode.VIDEO`), `faster-whisper` streaming ASR, OpenVINO Kokoro INT8 TTS (`pred_dur` tensor word timings), and Redis/in-memory state checkpointing.
- **Web Interface:** Next.js 14 calling workspace (`web_client/`) with dedicated `AudioWorkletNode` capture/playback, 60 FPS local `AnalyserNode` waveform orb, inline word-rollback diffs, live Intent DAG viewer, out-of-band confirmation modal, and offline `Replay Demo` simulator.

---

## Key Architecture Highlights

1. **Three-Plane Async Execution (`services/agent_core/event_bus.py`):**
   Separates **Control/Interrupt** (`Plane.CONTROL`, Priority 0), **Media/Data** (`Plane.DATA`, Priority 1), and **Playback Feedback** (`Plane.FEEDBACK`, Priority 2) so a `HARD_BARGE_IN` preempts pending LLM/tool work and flushes queued PCM frames deterministically (`< 1 ms` ring buffer drop).
2. **Multimodal Turn Arbitrator (`services/agent_core/arbitrator/`):**
   Combines Silero VAD v5 ONNX (`80 Hz` high-pass filter + soft-limiter AGC + `512`-sample hysteresis), F0/RMS prosody, MediaPipe FaceLandmarker (`lip_aperture_ratio`, `lip_velocity`, `gaze_aversion_prob`, rhythmic `head_nod_prob` with out-of-order timestamp guard), pure-backchannel phrase suppression, and Semantic EOU scoring into `BACKCHANNEL`, `THINKING_PAUSE`, `SOFT_CORRECTION`, `HARD_BARGE_IN`, or `END_OF_TURN`.
3. **Dual-Horizon Memory & `pred_dur` Rollback (`services/agent_core/memory/`, `synthesis/`):**
   Pairs each spoken word with exact duration boundaries derived from the OpenVINO Kokoro `pred_dur` tensor (`sum(pred_dur) * 600 == wav_samples`) and an asymmetric progressive clause splitter + pre-warmed [`OpenerAudioCache`](services/agent_core/synthesis/opener_cache.py). On barge-in, only words whose 50% midpoint elapsed before `played_audio_ms - jitter_compensation_ms` commit to LLM history (tagged `[INTERRUPTED_BY_USER]`), while unspoken suffixes park in a 6-second `recovery_cache`.
4. **Episodic Intent DAG & Safe Tool Execution (`intent_dag.py`, `intent_reconciler.py`, `tool_executor.py`):**
   Reconciles pre-/post-pause overrides (`SUPERSEDE`), slot conflicts, and stacked requests (`PENDING`) atomically while bounding history with a sliding archive window. Privileged tools (`deploy`) enforce out-of-band `confirmation_token` verification (`hmac.compare_digest`), never trusting spoken self-confirmation, and emit SHA-256 JSON audit receipts (`audit_artifacts/deploy_receipts/`).
5. **Security & Runtime Controls (`security.py`, `main.py`):**
   Enforces HS256 JWT auth on `/ws/call/{session_id}` (`4401` on invalid/missing tokens), disables `/auth/token` (`403`) outside `ENV=development`, fails startup outside dev on default LiveKit secrets or plaintext `ws://`, isolates untrusted transcripts inside `<untrusted_caller_data>` blocks, and redacts PII before checkpointing/logging.

---

## Repository Layout

| Directory | Purpose |
| :--- | :--- |
| [`services/agent_core/`](services/agent_core/) | FastAPI gateway, 3-plane EventBus, Arbitrator, Perception, Memory/DAG, Reasoning/Tools, Synthesis |
| [`contracts/`](contracts/) | Frozen JSON contract [`duplex_protocol_v2.json`](contracts/duplex_protocol_v2.json) mirrored in Pydantic & Zod |
| [`web_client/`](web_client/) | Next.js 14 calling console, `AudioWorkletNode` pipeline, Vitest & Playwright E2E suite |
| [`benchmarks/`](benchmarks/) | Split turnaround runner, Kokoro CPU vs. Iris Xe GPU probe, causal TurnBench/FDB evaluator, LiveKit/Redis probe |
| [`training/`](training/) | Bounded HF corpus fetcher, causal 12-dim feature extractor, PyTorch trainer & ONNX dev calibration gate |
| [`automation/`](automation/) | Secret/size hygiene preflight ([`preflight.py`](automation/preflight.py)) & checkpointed sequential overnight runner ([`overnight_runner.py`](automation/overnight_runner.py)) |
| [`tests/`](tests/) | Unit (`57` total tests collected across unit + integration) and live server/browser integration suites |
| [`config/`](config/) & [`infra/`](infra/) | Default YAML config, frozen arbitrator thresholds, persona specs, and Docker Compose (`livekit` + `redis`) |
| [`docs/`](docs/) | Architecture, Latency Budget, API Contracts, and Overnight Benchmarking guides |

---

## Quickstart

### 1. Python Backend & Test Suite (Windows / Linux)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -e ".[dev,rtc]"
pytest -v tests
```

### 2. Run the Agent Gateway & Next.js Calling UI
```bash
# Terminal 1 (development mode enables /auth/token)
ENV=development python -m uvicorn services.agent_core.main:app --host 127.0.0.1 --port 8091

# Terminal 2
cd web_client
npm install
NEXT_PUBLIC_WS_BASE=ws://127.0.0.1:8091 NEXT_PUBLIC_API_BASE=http://127.0.0.1:8091 npm run dev
```
> You can switch between **Replay Demo** (5 deterministic scripted protocol scenarios) and **Live Backend** directly from the top header bar.

### 3. Benchmarks, Training & Automated Overnight Runner
```bash
# Preflight security, secret regex, 50 MB tracked limit, and hardware check
python -m automation.preflight

# Head-to-head OpenVINO Kokoro CPU vs. Iris Xe iGPU TTFA & pred_dur parity probe
python -m benchmarks.kokoro_ttfa_benchmark

# Real HF dataset cache (<=200 MB), ONNX retrain & strict dev-split calibration gate
python -m training.download_datasets --pull-hf-hub --max-cache-mb 200
python -m training.export_onnx --retrain-real
python -m benchmarks.turnbench_fdb_evaluator

# Live OpenVINO TTS duplex benchmark (Loopback SSE or Local Ollama CPU)
python -m benchmarks.full_duplex_bench_runner --live-llm --live-tts
python -m benchmarks.full_duplex_bench_runner --live-llm --live-tts --ollama-model llama3.2:3b --output-tag ollama

# Checkpointed sequential 10-stage verification pipeline
python -m automation.overnight_runner --run-id verify_01 --cooldown-sec 18.0
```

---

## Measured Empirical Baseline (`cpu_only`, `overnight_final_run`)

All metrics below are directly measured on a 12-thread CPU host (`15.7 GB` RAM, no NVIDIA CUDA GPU) in [`audit_artifacts/overnight/overnight_final_run/morning_report.md`](audit_artifacts/overnight/overnight_final_run/morning_report.md) (**`9 PASS · 0 FAIL · 1 BLOCKED_ENV`**):

| Benchmark / Suite | Measured Outcome | Notes / Hardware Constraints |
| :--- | :--- | :--- |
| **Pytest Suite (`pytest -v tests`)** | `56 passed, 1 skipped` | Containerized LiveKit/Redis integration skipped when `:7880`/`:6379` are down |
| **Frontend & Playwright E2E** | `tsc` `0` errs · `11/11` Vitest · `6/6` Chromium E2E | Covers 5 Replay scenarios + live dual-server FastAPI WebSocket `?protocol=v2` |
| **Loopback SSE + OpenVINO Kokoro** | `cpu_local_gate: true` · `2.17x` RTF · `0` underruns · `100.0%` RAA/FIRR/MCRS | `L_stop` P95 `1.05 ms` · Cached opener TTFA P95 `0.055 ms` · Dynamic Clause-1 TTFA P95 `1235.1 ms` (`production_350ms_gate: false` on CPU) |
| **Local Ollama CPU + OpenVINO Kokoro** | `1.89x` RTF · `0` underruns · `100.0%` RAA/FIRR/MCRS · Opener P95 `0.063 ms` | CPU LLM inference latency: `llama3.2:3b` P95 `14,795.9 ms`; `gemma2:latest` P95 `12,994.9 ms` |
| **CPU vs. Iris Xe iGPU TTS Probe** | CPU (`2` threads): `1438.2 ms` 4w P50 (`1.62x` RTF) vs. GPU Static `[1, 48]`: `21,950.4 ms` (`0.10x`) | `CPU (INFERENCE_NUM_THREADS=2)` locked as default |
| **Causal Held-Out TurnBench / FDB** | FDB v1.5 Backchannel FIRR `92.31%` · Bg/Side Rejection `100.0%` · EOT `+200ms` AUC `0.8982` · INT `+500ms` AUC `0.9024` | Evaluated strictly on held-out `test` split (`zhaochenyang20/full-duplex-bench`, `amaai-lab/DisfluencySpeech`); gated HF repos logged; `INT +200ms` AUC `0.507` before 240 ms Whisper decode in audio-only streams |
| **LiveKit + Redis Compose Stage** | `BLOCKED_ENV` | Local SDK contracts verified; Docker Compose stage blocked when local Docker Linux engine / daemon is stopped |

---

## Documentation Index

- [Architecture & Three-Plane Model](docs/architecture.md)
- [Latency Budget vs. Measured Reality](docs/latency_budget.md)
- [WebSocket `?protocol=v2` & Legacy API Contracts](docs/api_contracts.md)
- [Overnight Automation, HF Datasets & TurnBench Evaluation](docs/benchmarks_and_overnight.md)
- [Web Client Calling Console](web_client/README.md)
- [DOX Workspace Contract](AGENTS.md)
