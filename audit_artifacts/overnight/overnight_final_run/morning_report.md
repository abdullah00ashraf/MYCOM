# MYCOM Overnight Automation Report

- **Generated (UTC):** 2026-12-24T18:35:03Z
- **Run Directory:** `C:\Producttolaunch\MYCOM\audit_artifacts\overnight\overnight_final_run`
- **Pre-Flight Security & Size Gate:** PASS
- **Counts:** `9 PASS` · `0 FAIL` · `1 BLOCKED_ENV` · `0 SKIPPED`

| Stage | Status | Duration (s) | Exit Code | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `preflight` | **PASS** | `8.46` | `0` | Completed cleanly |
| `tts_bucket_probe` | **PASS** | `307.1` | `0` | Completed cleanly |
| `hf_dataset_sync` | **PASS** | `2.23` | `0` | Completed cleanly |
| `train_and_export_onnx` | **PASS** | `43.18` | `0` | Completed cleanly |
| `turnbench_fdb_eval` | **PASS** | `27.95` | `0` | Completed cleanly |
| `loopback_duplex_bench` | **PASS** | `128.83` | `0` | Completed cleanly |
| `ollama_duplex_bench` | **PASS** | `368.46` | `0` | Completed cleanly |
| `pytest_full` | **PASS** | `150.7` | `0` | Completed cleanly |
| `web_client_qa` | **PASS** | `114.74` | `0` | Completed cleanly |
| `livekit_redis_resilience` | **BLOCKED_ENV** | `0.0` | `None` | Docker daemon stopped (run with --allow-docker-autostart or start Docker Desktop) |
