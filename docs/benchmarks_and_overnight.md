# Overnight Automation, Real Datasets & Causal TurnBench Evaluation

## 1. Checkpointed Overnight Pipeline (`automation/`)

[`automation/overnight_runner.py`](../automation/overnight_runner.py) runs sequential hardware-safe validation stages with `INFERENCE_NUM_THREADS=2`, configurable inter-stage thermal cooldowns (`--cooldown-sec`), process-tree timeout enforcement, checkpoint resume (`--resume <run_id>`), and RAM headroom gating:

| Order | Stage | Verification Script | Key Outputs |
| :---: | :--- | :--- | :--- |
| 1 | `preflight` | `python -m automation.preflight` | [`audit_artifacts/preflight_capabilities.json`](../audit_artifacts/preflight_capabilities.json) |
| 2 | `tts_bucket_probe` | `python -m benchmarks.kokoro_ttfa_benchmark` | CPU (`2T`, `4T`) vs. Iris Xe `GPU` (Dynamic & Static Bucket `[1, 48]`) |
| 3 | `hf_dataset_sync` | `python -m training.download_datasets --pull-hf-hub --max-cache-mb 200` | [`training/artifacts/dataset_manifests.json`](../training/artifacts/dataset_manifests.json) |
| 4 | `train_and_export_onnx` | `python -m training.export_onnx --retrain-real` | `backchannel_arbitrator_fp32/int8.onnx` & `dev`-only calibration |
| 5 | `turnbench_fdb_eval` | `python -m benchmarks.turnbench_fdb_evaluator` | [`benchmarks/reports/turnbench_fdb_report.json`](../benchmarks/reports/turnbench_fdb_report.json), `probs-int.json`, `probs-eot.json` |
| 6 | `loopback_duplex_bench` | `python -m benchmarks.full_duplex_bench_runner --live-llm --live-tts` | [`benchmarks/reports/fdb_report.json`](../benchmarks/reports/fdb_report.json) |
| 7 | `ollama_duplex_bench` | `python -m benchmarks.full_duplex_bench_runner --live-llm --live-tts --ollama-model llama3.2:3b --output-tag ollama` | [`benchmarks/reports/fdb_report_ollama.json`](../benchmarks/reports/fdb_report_ollama.json) (unloads models between runs) |
| 8 | `pytest_full` | `pytest -v tests` | Full unit + integration verification |
| 9 | `web_client_qa` | `tsc`, `vitest`, `next build`, `playwright test` | Chromium E2E across Replay + Live servers |
| 10 | `livekit_redis_resilience` | `python -m benchmarks.livekit_redis_resilience_eval` | LiveKit SFU + Redis persistence (`BLOCKED_ENV` when Docker stopped) |

---

## 2. Bounded Open-Access Hugging Face Corpora (`178.15 MB <= 200 MB`)

Downloaded into `MYCOM/.cache/hf_datasets` without altering user Hugging Face login credentials:

- `zhaochenyang20/full-duplex-bench`: `v1.5/user_backchannel.zip` (`22.11 MB`), `v1.5/background_speech.zip` (`23.51 MB`), `v1.5/talking_to_other.zip` (`27.37 MB`) — read directly from zip streams to avoid extracted disk bloat.
- `amaai-lab/DisfluencySpeech`: `data/validation-00000-of-00001.parquet` (`70.76 MB`, 250 annotated spontaneous speech clips with `{F}`, `{D}`, `[reparandum + repair]` markers).
- `hirotakahiraki/candor-turntaking-annotations`: `data/train-00000-of-00001.parquet` (`34.41 MB`, 172,591 conversational turn rows).
- **Honesty Disclosure:** `mundo-ai/turn-benchmark-dev` and `betterup/candor-full-duplex-bench` were probed via Hub API and logged as `GATED` (`403` access restricted). Audio corpora lack synchronized video (`visual_modality_note: audio_only_corpora_neutral_visual_priors_0.0`).

---

## 3. Causal Split Isolation & Dev-Only ONNX Gating

- [`preprocess_multimodal.py`](../training/preprocess_multimodal.py) assigns episode IDs deterministically via `sha256` buckets (`70% train / 15% dev / 15% test`: `1554 / 329 / 363` extracted frames).
- [`export_onnx.py`](../training/export_onnx.py) evaluates `dev`-split `INT` AUC and `FIRR` for rule-only `DecisionFusion` (`0.9886` dev `INT` AUC, `1.0` dev `FIRR`, `0.7745` recall) against additive ONNX blend weights (`0.15`, `0.25`, `0.35`, best `0.9508`) and keeps `onnx_classifier.enabled: false` in [`config/turn_arbitrator_thresholds.yaml`](../config/turn_arbitrator_thresholds.yaml) so `DecisionFusion` never regresses on `dev`.
- [`turnbench_fdb_evaluator.py`](../benchmarks/turnbench_fdb_evaluator.py) evaluates strictly on the held-out `test` split aligned to VAD acoustic speech onset (`INT`) and offset (`EOT`) with transcripts delayed by `240 ms` continuous speech to mirror `WhisperStreamingASR.decode_interval_ms`.
