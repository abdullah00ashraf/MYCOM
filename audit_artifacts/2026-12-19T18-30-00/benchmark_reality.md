# Benchmark Reality vs. Claimed Targets

**Audit Timestamp:** `2026-12-19T18:30:00+05:30`  
**Hardware / Runtime:** `12th Gen Intel(R) Core(TM) i5-1235U` (10C/12T), `15.7 GB RAM`, `CUDA: False`, `torch 2.12.0+cpu`, `onnxruntime 1.24.4`, Docker daemon stopped.

---

## Release Gate Evaluation (Section 5 Matrix)

| # | Gate Criterion | Target | Measured Reality | Verdict |
|---|---|---|---|---|
| 1 | E2E Conversational Latency | `p50 <= 250ms, p95 <= 350ms` | `134.79ms / 146.18ms` (local deterministic LLM/TTS); live vLLM/Whisper/Kokoro `BLOCKED_ENV` | `BLOCKED_ENV` |
| 2 | Barge-In Audio Flush Latency | `p99 <= 20ms` on wire | Ring buffer `p99 = 0.0036ms` (200 trials), **but WS/WebRTC outbound audio wire is disconnected** | `FAIL` |
| 3 | Word-Timestamp Rollback Fidelity | `100%` exact across 50+ trials | `60/60` exact against formant timestamps, **but timestamps use char-count heuristic (RoE-1) & race drops Turn 1** | `FAIL` |
| 4 | Backchannel False-Interrupt Rate | `<= 5%` on FDB v1.5 / TurnBench | `0%` on synthetic probe; external FDB/TurnBench audio `BLOCKED_ENV`; cough burst triggers `vad=1.0`, `"awaiting"` triggers `HARD_BARGE_IN` | `BLOCKED_ENV` |
| 5 | TurnBench v2 Causal AUC (+200ms) | `>= 0.85` EOT & INT AUC | `1.000` on 60 synthetic 20ms PCM probes; external TurnBench v2 dataset `BLOCKED_ENV` | `BLOCKED_ENV` |
| 6 | Pause Reconciliation Accuracy | `>= 92%` on FDB v3.0 & Frantic | External FDB v3.0 `BLOCKED_ENV`; local stress fails `...and also` priority inversion (`e2`) & `"and don't forget to"` carryover (`e3`) | `FAIL` |
| 7 | EVA Pass^3 Consistency (10dB SNR) | `>= 85%` | External ServiceNow EVA bot-to-bot suite `BLOCKED_ENV` | `BLOCKED_ENV` |
| 8 | Open P0 Defects | `0` P0 defects | `5` open P0 defects (`B-01`, `B-02`, `D-01`, `D-02`, `F-01`) | `FAIL` |

---

## Detailed Benchmark Suite Results

### Benchmark 1: Willow Inference & Edge Acoustic Efficiency Suite
* **Status:** **`BLOCKED_ENV`** for CTranslate2/CUDA Whisper ASR WER/ZER & 10x concurrent WebRTC live media streams.
  * **Missing Dependencies / Setup:**
    ```powershell
    pip install faster-whisper kokoro livekit
    # Requires NVIDIA GPU with CUDA + running Docker stack (docker compose -f infra/docker-compose.yml -f infra/docker-compose.gpu.yml --profile llm up)
    ```
* **Measured Local CPU Subsystems (Non-Mocked DSP/PCM):**
  * Formant PCM TTS synthesis throughput (`KokoroEngine` fallback): `1151.9x` realtime (`total_audio_sec / wall_sec`).
  * 10x concurrent 1-second `VADEngine` + `ProsodyAnalyzer` streams (`16kHz`, 20ms frames): `0.1251s` total wall time (`79.92x` realtime multiple).
  * `VADEngine` DSP fallback speech detection rate across `5dB`, `10dB`, `15dB` SNR synthetic speech bursts: `1.000`, `1.000`, `1.000` — **however**, `probe_phase_c_acoustic_edge_cases` revealed a `1.0` false-positive VAD spike on a `240ms` broadband cough burst and `113.51` unclipped `rel_energy` on saturated `int16` mic input.

### Benchmark 2: Full-Duplex-Bench (FDB v1.0 / v1.5 / v2.0 / v3.0) + IndicFDB
* **Status:** **`BLOCKED_ENV`** for `nvidia/parakeet-tdt-0.6b-v2`, CANDOR video/audio subsets, FDB-v2 Automated Examiner over WebRTC, FDB-v3.0 disfluent tool calling, and IndicFDB.
  * **Missing Dependencies / Setup:**
    ```powershell
    pip install faster-whisper livekit datasets
    python -m training.download_datasets --pull-hf-hub
    # Mount CANDOR / Full-Duplex-Bench / Parakeet-TDT-0.6b-v2 checkpoints and start LiveKit SFU + vLLM containers
    ```
* **Existing Local Runner (`benchmarks/full_duplex_bench_runner.py`) Critique:**
  * Reported `FIRR=100%`, `RAA=100%`, `MCRS=100%`, `L_stop_p95=0.5021ms`, `turnaround_p95=146.178ms`.
  * **RoE-2 Disqualification Note:** `benchmarks/frantic_caller_simulator.py:67-105` injects constructed `VADFrameResult` / `ProsodyFeatures` / `VisualCueFeatures` structs directly into `DecisionFusion.evaluate()`, bypassing real acoustic/video perception and LiveKit transport. Those 100% scores do **not** reflect production reality.

### Benchmark 3: TurnBench v2 (Causal Frame-Level Turn-Taking)
* **Status:** **`BLOCKED_ENV`** for official TurnBench v2 dual-channel datasets.
  * **Missing Setup:** Download TurnBench v2 audio/annotation corpus and run causal per-frame scoring against `silero_vad_v5.onnx` + `faster-whisper`.
* **Measured Causal 20ms PCM Probe (No Mocked Layer-2 Structs):**
  * Executed `run_causal_turnbench_and_20_frantic_scenarios()` streaming 20ms `16kHz` PCM frames causally through `VADEngine` + `ProsodyAnalyzer` + `DecisionFusion` over 30 EOT trials and 30 INT trials:
    * **EOT Track:** `AUC = 1.0`, `Balanced Accuracy (@0.62) = 1.0` (`0.957` on complete falling-pitch turns vs. `0.129` on paused incomplete fragments).
    * **INT Track:** `AUC = 1.0`, `Balanced Accuracy (@0.72) = 1.0` (`0.930` on sustained high-energy stops vs. `0.4633` on short backchannels).
  * **Failure Transcript Caveat:** When `"awaiting response"` is supplied as ASR text during agent speech, substring matching fires `HARD_BARGE_IN` falsely (`probe_phase_c_acoustic_edge_cases`).

### Benchmark 4: ServiceNow EVA (End-to-End Bot-to-Bot Suite)
* **Status:** **`BLOCKED_ENV`**
  * **Missing Setup:** Requires running LiveKit SFU (`infra/livekit.yaml`), vLLM endpoints (`vllm-primary`, `vllm-reconciler`), and ServiceNow EVA user-simulator container.

### Benchmark 5: DeepEval Voice + VoiceBench + 20-Scenario Adversarial Frantic-Caller Suite
* **DeepEval / VoiceBench Status:** **`BLOCKED_ENV`** (`pip install deepeval` + audio-native LLM judge API/local VLM required).
* **Custom Adversarial Probe Suite Results (`probe_raw.json`):**
  * `5x_rapid_barge_ins`: **PASS** (`5/5` ring buffer flushes `<= 0.005ms`, `[INTERRUPTED_BY_USER]` recorded).
  * `3x_pause_reversals_one_call`: **PASS** (`3/3` transitions marked `SUPERSEDED`).
  * `dual_modality_nod_vs_wait_hold_on`: **PASS** (acoustic `"wait, hold on"` overrode visual head nod cleanly).
  * `turn15_queued_turn2_secondary_intent`: **PASS** (Turn 2 `get_memory_stats` stayed preserved as `PENDING` at Turn 15).
  * **Failed Adversarial Traces:**
    * *Concurrent Turn Race (`phase_d_concurrency_race`):* **FAIL** — concurrent `user_utterance` dropped Turn 1 from `CommittedHistory` with no rollback marker.
    * *Pre/Post-Pause Ellipsis Stacking (`e2`):* **FAIL** — `"Check node A latency"` + `"...and also pull the billing error logs."` demoted `Check node A latency` to `PENDING` and elevated the secondary request to `ACTIVE`.
    * *Nested Carryover (`e3`):* **FAIL** — `"...and don't forget to summarize the memory spike I mentioned earlier"` collapsed into a single `ACTIVE` node with no `PENDING` carryover queue node.
    * *Spoken Injection & PII (`phase_f_security_resilience`):* **FAIL** — auto-executed `deploy(environment="production")` from spoken text and stored unredacted email/SSN in `RedisCheckpointStore`.
