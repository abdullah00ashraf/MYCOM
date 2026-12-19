# AGENTS.md: MYCOM Full-Duplex Multimodal Calling Agent

## Purpose
Local DOX work contract for `c:\Producttolaunch\MYCOM` implementing the **Full-Duplex Multimodal Real-Time Calling Agent** blueprint (Speculative State-Graph with Dual-Horizon Memory & Episodic Intent DAG).

## Ownership
* **Owner**: Abdullah Ashraf (`abdullah00ashraf`)
* **Scope**: Strictly self-contained within `c:\Producttolaunch\MYCOM`.

## Local Contracts
1. **Strict Write Boundary**: All files, code, assets, configs, weights, and generated benchmark reports must reside exclusively inside `c:\Producttolaunch\MYCOM`. Never modify or move files outside `MYCOM`.
2. **Specification Fidelity**: Every schema, module boundary, equation, metric, config, and directory matches the Project Blueprint (`docs/architecture.md`, `docs/latency_budget.md`, `docs/api_contracts.md`).
3. **Zero Credentials & Size Guard**: Never commit plaintext secrets or binary files > 50 MB. Keep `.env` untracked and `.env.example` placeholder-only.
4. **Anti-AI-Slop Engineering**: No stubbed placeholders pretending to be finished code, no hardcoded fake metrics, no silent exception swallowing, and no shallow pass-through abstractions. All math, DSP, ring-buffer flush, rollback, DAG reconciliation, and evaluation logic must execute deterministically and pass unit + integration tests.

## Work Guidance
* Run Python commands with `PYTHONPATH=c:\Producttolaunch\MYCOM` or editable install (`pip install -e .[dev]`).
* Target latency invariants: end-to-end conversational turnaround <= 300 ms, hard barge-in audio flush <= 150 ms, ring buffer drop <= 15 ms, RAA >= 96% within +/- 1 word, FIRR >= 90%, MCRS >= 88%.

## Verification
* Unit & integration suite: `pytest -v`
* Rollback & FDB benchmarks: `python -m benchmarks.full_duplex_bench_runner`
* Frontend production build: `npm --prefix web_client run build`

## Child DOX Index
* `services/agent_core/` — Real-time Python orchestration engine (Transport, Arbitrator, Perception, Memory, Reasoning, Synthesis)
* `web_client/` — Next.js WebRTC calling UI and live telemetry debugger
* `training/` — Multimodal dataset preprocessing, backchannel classifier training, and ONNX export
* `benchmarks/` — Full-Duplex-Bench runner, Frantic Caller simulator, and rollback accuracy evaluator
* `tests/` — Unit and integration test suites
