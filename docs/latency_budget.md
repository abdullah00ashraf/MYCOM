# Latency Budget vs. Measured Reality

## 1. Design Targets (GPU Production Architecture)

The architecture targets sub-`300 ms` conversational turnaround when paired with GPU-accelerated LLM/TTS serving (`vLLM` + dedicated GPU neural TTS):

| Stage | Subsystem | Target Budget | Mechanism |
| :--- | :--- | :--- | :--- |
| 1. Media Ingest | WebRTC + AEC + Silero VAD | `<= 30 ms` | `20 ms` `16 kHz` PCM frames, causal `80 Hz` HPF/AGC & Silero v5 ONNX (`vad_engine.py`) |
| 2. Arbitration | EOU + Prosody + Vision Fusion | `<= 45 ms` | DSP prosody (`prosody_analyzer.py`), MediaPipe VIDEO landmarks (`visual_cues.py`), word-boundary lexicons |
| 3. Streaming ASR | Incremental Transcript | `<= 55 ms` | Single-flight `240 ms` decode stride + end-of-speech flush (`whisper_streaming.py`) |
| 4. Intent DAG | Pre/Post-Pause Reconciliation | `<= 20 ms` | Deterministic slot-conflict & ellipsis connectors + optional remote reconciler (`intent_reconciler.py`) |
| 5. LLM TTFT | First Reasoning Token | `<= 95 ms` | Pooled OpenAI-compatible SSE + pause-triggered speculative prefetch (`speculative_manager.py`) |
| 6. TTS TTFA | First Playable Audio Chunk | `<= 45 ms` | Pre-warmed `OpenerAudioCache` greetings/pivots + progressive micro-clause synthesis |
| **Hard Barge-In** | **Interrupt Flush to Silence** | **`<= 150 ms` (target `<= 20 ms`)** | O(1) `AudioRingBuffer.flush()` + epoch fencing + AudioWorklet port flush |

---

## 2. Measured Reality on Local `cpu_only` Hardware

Measurements below come from [`audit_artifacts/overnight/overnight_final_run/`](../audit_artifacts/overnight/overnight_final_run/morning_report.md) on a `12`-thread CPU host (`15.7 GB` RAM, no CUDA GPU, `INFERENCE_NUM_THREADS=2`):

| Metric | Measured Result | Conditions & Notes |
| :--- | :--- | :--- |
| **Ring Buffer & Barge-In `L_stop` P95** | `0.0029 ms` mean flush / `1.0527 ms` P95 (`L_stop`) | Loopback + OpenVINO Kokoro (`fdb_report.json`) |
| **Cached Opener TTFA (`greeting` / pivots)** | `0.042 ms` P50 / `0.055 ms` P95 | Pre-synthesized OpenVINO Kokoro INT8 PCM via `OpenerAudioCache` |
| **SSE Loopback Text Turnaround** | `8.065 ms` P50 / `10.603 ms` P95 | `LOCAL_SSE_LOOPBACK` (`fdb_report.json`) |
| **OpenVINO Kokoro Dynamic Clause-1 TTFA** | `1153.05 ms` P50 / `1235.10 ms` P95 (`2.17x` RTF, `0` underruns) | `OpenVINO/Kokoro-82M-int8-ov` on CPU (`INFERENCE_NUM_THREADS=2`); exceeds 350 ms GPU production gate on CPU alone |
| **OpenVINO Kokoro Iris Xe iGPU Probe** | Dynamic: `13.09 s` P50 (`0.16x`); Static `[1, 48]`: `21.95 s` P50 (`0.10x`) | Benchmarked head-to-head against CPU (`1.44 s` 4w P50, `1.62x`); CPU locked as default (`kokoro_ttfa_benchmark.py`) |
| **Local Ollama CPU (`llama3.2:3b`)** | Text P50 `12,726.3 ms` / P95 `14,795.9 ms`; Dynamic Voice P95 `16,354.6 ms` | Real local 3B CPU generation; cached openers remain `0.063 ms` P95 (`fdb_report_ollama.json`) |
| **Local Ollama CPU (`gemma2:latest`)** | Text P50 `11,277.7 ms` / P95 `12,994.9 ms`; Dynamic Voice P95 `14,285.4 ms` | Sequential post-unload comparison run (`fdb_report_ollama.json`) |
