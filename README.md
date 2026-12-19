# Full-Duplex Multimodal Real-Time Calling Agent

**Architecture:** Speculative State-Graph with Dual-Horizon Memory & Episodic Intent DAG  
**Modality:** Bidirectional Real-Time Voice (16/24 kHz PCM) + Adaptive Video (1–2 FPS) via WebRTC  
**Latency Targets:** $\le 300\text{ ms}$ conversational turnaround; $\le 150\text{ ms}$ hard barge-in audio flush

---

## Core Innovations

1. **Dual-Horizon Memory & Word-Level Rollback (`services/agent_core/memory/`):**
   Tracks `Speculative Buffer` tokens paired with acoustic `[start_ms, end_ms]` boundaries from streaming TTS. When `HARD_BARGE_IN` arrives, outbound PCM buffers flush in $< 15\text{ ms}$ and only words with $\ge 50\%$ acoustic playback before flush commit to LLM history (with `[INTERRUPTED_BY_USER]`), preserving discarded suffixes in a 6-second TTL `recovery_cache`.
2. **Episodic Intent DAG & Pre/Post-Pause Reconciliation (`intent_dag.py`, `intent_reconciler.py`):**
   Parses pauses and mid-turn pivots (`MERGE`, `SUPERSEDE`, `APPEND_QUEUE`) so superseded instructions cancel in-flight speculative tools while stacked secondary requests stay queued as `PENDING` nodes.
3. **Multimodal Turn Arbitrator (`services/agent_core/arbitrator/`):**
   Fuses Silero VAD v5, F0/RMS prosody, MediaPipe facial landmarks (lip aperture velocity, gaze aversion, head nods), and semantic EOU scoring into `BACKCHANNEL`, `THINKING_PAUSE`, `HARD_BARGE_IN`, or `END_OF_TURN`.
4. **Three-Plane Async Runtime (`services/agent_core/event_bus.py`):**
   Separates **Control/Interrupt** (Priority 0), **Data** (Priority 1), and **Playback Feedback** (Priority 2) to eliminate head-of-line blocking.

## Quickstart

### 1. Python Backend & Tests
```bash
pip install -e ".[dev]"
pytest -v
```

### 2. Full-Duplex Benchmarks & Rollback Evaluation
```bash
python -m benchmarks.rollback_accuracy_eval
python -m benchmarks.full_duplex_bench_runner
```

### 3. Live Agent Gateway & Next.js Debugger UI
```bash
# Terminal 1: Start Agent Core WebSocket/WebRTC gateway
python -m uvicorn services.agent_core.main:app --host 0.0.0.0 --port 8080

# Terminal 2: Start Next.js Calling UI + Memory Diff & Intent DAG Debugger
npm --prefix web_client install
npm --prefix web_client run dev
```

### 4. Turn Arbitrator Training & ONNX Export
```bash
python -m training.preprocess_multimodal
python -m training.train_backchannel_classifier
python -m training.export_onnx
```

## Documentation
- [Architecture & Three-Plane Model](docs/architecture.md)
- [Latency Budget Breakdown](docs/latency_budget.md)
- [EventBus & DataChannel API Contracts](docs/api_contracts.md)
