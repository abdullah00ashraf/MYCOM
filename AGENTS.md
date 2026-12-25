# AGENTS.md: MYCOM Full-Duplex Multimodal Calling Agent

## Purpose
Local DOX work contract for `c:\Producttolaunch\MYCOM` implementing the **Full-Duplex Multimodal Real-Time Calling Agent** (Speculative State-Graph with Dual-Horizon Memory, `?protocol=v2` typed contracts, and Episodic Intent DAG).

## Ownership
* **Owner**: Abdullah Ashraf (`abdullah00ashraf`)
* **Scope**: Strictly self-contained within `c:\Producttolaunch\MYCOM`.

## Local Contracts
1. **Strict Write Boundary**: All files, code, assets, configs, weights, caches (`.cache/`), and generated benchmark reports must reside exclusively inside `c:\Producttolaunch\MYCOM`. Never modify or move files outside `MYCOM`.
2. **Specification Fidelity**: Keep [`contracts/duplex_protocol_v2.json`](contracts/duplex_protocol_v2.json), [`services/agent_core/contracts/protocol_v2.py`](services/agent_core/contracts/protocol_v2.py), and [`web_client/src/contracts/protocolV2.ts`](web_client/src/contracts/protocolV2.ts) strictly synchronized, alongside [`docs/architecture.md`](docs/architecture.md), [`docs/latency_budget.md`](docs/latency_budget.md), and [`docs/api_contracts.md`](docs/api_contracts.md).
3. **Zero Credentials & Size Guard**: Never commit plaintext secrets or files > 50 MB. Keep `.env` untracked, `.env.example` placeholder-only, and verify via `python -m automation.preflight`.
4. **Evidence-Only Engineering**: Preserve `pred_dur` neural word alignment (`sum(pred_dur) * 600 == wav_samples`) — zero character-count alignment fallbacks. Report CPU limits, `GATED` repos, and `BLOCKED_ENV` states transparently; never mask CPU latency as a `< 350 ms` GPU production pass.
5. **Hardware Thermal & Memory Safety**: Keep `INFERENCE_NUM_THREADS=2` for local OpenVINO/PyTorch runs, run heavy benchmarks sequentially via `automation/overnight_runner.py` with cooldown intervals, cap `.cache/hf_datasets` at `<= 200 MB`, and unload local Ollama weights (`keep_alive: 0`) when done.

## Verification
* Hygiene & security gate: `python -m automation.preflight`
* Python unit & integration suite: `pytest -v tests`
* Full-duplex benchmark (live TTS + SSE loopback): `python -m benchmarks.full_duplex_bench_runner --live-llm --live-tts`
* Causal held-out TurnBench/FDB evaluation: `python -m benchmarks.turnbench_fdb_evaluator`
* Frontend QA: `npx tsc --noEmit`, `npx vitest run`, `npm run build`, and `npx playwright test` inside `web_client/`
* CI mirror workflow: `.github/workflows/ci.yml`

## Child DOX Index
* `services/agent_core/` — Real-time Python engine (Transport, Arbitrator, Bot FSM/Personas, Contracts, Perception, Memory/DAG, Reasoning/Tools, Synthesis)
* `contracts/` — Frozen JSON schema & wire examples for `?protocol=v2`
* `web_client/` — Next.js 14 calling console, `AudioWorkletNode` DSP capture/playback, Vitest + Playwright E2E
* `training/` — Bounded HF dataset sync (`download_datasets.py`), causal feature extraction, PyTorch trainer, ONNX export & dev calibration
* `benchmarks/` — Split turnaround runner, OpenVINO CPU vs. Iris Xe GPU probe, causal TurnBench/FDB evaluator, LiveKit/Redis resilience verifier
* `automation/` — Secret/size/capability preflight and checkpointed sequential overnight orchestrator
* `config/` & `infra/` — Runtime configuration, frozen arbitrator thresholds, persona specs, LiveKit/Redis Docker Compose
* `docs/` — Architecture, latency budget, API contracts, and overnight benchmark documentation
* `tests/` — Unit and integration suites (`tests/unit/`, `tests/integration/`)
