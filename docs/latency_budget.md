# Latency Budget Specification

## End-to-End Conversational Turnaround Target: `<= 290 ms` (Budget Ceiling `<= 300 ms`)

| Stage | Subsystem | Target Budget | Implemented Mechanism |
|---|---|---|---|
| 1. Media Ingest | WebRTC + AEC + Silero VAD | `<= 30 ms` | 20 ms 16 kHz PCM frames; ONNX CPU pinning (`vad_engine.py`) |
| 2. Arbitration | EOU + Prosody + Lip Fusion | `<= 45 ms` | Parallel sliding-window DSP (`prosody_analyzer.py`, `visual_cues.py`) + quantized ONNX fusion |
| 3. Streaming ASR | Incremental Transcript | `<= 55 ms` | LocalAgreement-2 prefix commitment overlapped with active speech (`base_asr.py`) |
| 4. Intent DAG | Multi-context State Patch | `<= 20 ms` | Grammar-constrained JSON decoding (`intent_reconciler.py`) |
| 5. LLM TTFT | First Reasoning Token | `<= 95 ms` | vLLM prefix caching + `THINKING_PAUSE` speculative prefetch (`speculative_manager.py`) |
| 6. TTS TTFB | First Playable Audio Chunk | `<= 45 ms` | Clause-level micro-chunking with word alignment (`kokoro_engine.py`) |
| **Total Turnaround** | **E2E Speech-to-Audio** | **`<= 290 ms`** | **Overlapped three-plane async execution** |

## Hard Barge-In Flush Budget: `<= 120 ms` (Hard Ceiling `<= 150 ms`)

1. VAD + Arbitrator trigger `HARD_BARGE_IN` on `Plane.CONTROL`.
2. `AudioRingBuffer.flush()` executes in `< 1 ms` (verified `< 15 ms` invariant in `tests/unit/test_audio_ring_buffer.py`).
3. Generation epoch increment invalidates any in-flight TTS chunks already queued on `asyncio`.
4. `RollbackEngine` reconciles `Speculative Buffer` against `played_audio_ms - jitter_buffer_compensation_ms`.
