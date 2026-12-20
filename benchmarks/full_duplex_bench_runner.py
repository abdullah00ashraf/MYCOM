"""Full-Duplex-Bench (FDB) evaluation suite runner generating JSON and HTML reports."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.frantic_caller_simulator import run_frantic_caller_suite
from benchmarks.rollback_accuracy_eval import evaluate_rollback_accuracy
from services.agent_core.config import load_agent_config
from services.agent_core.main import CallingAgentSession


class _LocalSSEHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A003
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw_body = self.rfile.read(length) if length > 0 else b""
        try:
            req = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except Exception:
            req = {}

        if not req.get("stream", False):
            # Reconciler JSON response path
            msg_payload = {"operations": [{"op": "NEW_INTENT", "target_intent_id": None, "span": "check server alpha", "entities": {"target_node": "node_alpha", "action": "inspect"}}]}
            body = json.dumps({"choices": [{"message": {"content": json.dumps(msg_payload)}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        tokens = [
            "Checked ",
            "server ",
            "alpha ",
            "and ",
            "all ",
            "readiness ",
            "checks ",
            "are ",
            "healthy ",
            "now.",
        ]
        try:
            for tok in tokens:
                chunk = {"choices": [{"delta": {"content": tok}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.002)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


async def measure_turnaround_latency(
    trials: int = 15,
    use_remote_llm: bool = False,
    primary_url: str | None = None,
) -> dict[str, Any]:
    """Measures real end-to-end conversational turnaround with speculative pause prefetching."""
    cfg = load_agent_config()
    if primary_url:
        cfg.reasoning.primary_url = primary_url
        cfg.reasoning.reconciler_url = primary_url
    session = CallingAgentSession(
        session_id="bench_latency",
        config=cfg,
        use_remote_llm=use_remote_llm,
    )
    await session.start()
    latencies_ms: list[float] = []
    cache_hits = 0

    try:
        for i in range(trials):
            prompt = f"Check server alpha status batch {i}"
            # Simulate THINKING_PAUSE speculative prefetch before END_OF_TURN
            await session.reconciler.reconcile(session.dag, "", prompt)
            await session.speculative.start_prefetch(session.store, session.dag, prompt)
            await asyncio.sleep(0.04)

            t0 = time.perf_counter_ns()
            await session.process_user_utterance(prompt)
            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            latencies_ms.append(round(elapsed_ms, 3))
            if session._last_latency.speculative_cache_hit:
                cache_hits += 1
    finally:
        await session.close()

    return {
        "trials": trials,
        "llm_mode": "REMOTE_OPENAI_SSE"
        if (use_remote_llm and os.getenv("VLLM_BASE_URL"))
        else ("LOCAL_SSE_LOOPBACK" if use_remote_llm else "LOCAL_DETERMINISTIC"),
        "speculative_cache_hits": cache_hits,
        "turnaround_p50_ms": round(float(np.percentile(latencies_ms, 50)), 3),
        "turnaround_p95_ms": round(float(np.percentile(latencies_ms, 95)), 3),
    }


async def run_all_benchmarks(
    reports_dir: Path = Path("benchmarks/reports"),
    live_llm: bool = False,
    live_tts: bool = False,
    tts_trials: int = 10,
) -> dict[str, Any]:
    loopback_server: ThreadingHTTPServer | None = None
    loopback_url: str | None = None
    llm_mode = "LOCAL_DETERMINISTIC"
    if live_llm:
        env_url = os.getenv("VLLM_BASE_URL")
        if env_url:
            loopback_url = env_url
            llm_mode = "REMOTE_OPENAI_SSE"
        else:
            loopback_server = ThreadingHTTPServer(("127.0.0.1", 0), _LocalSSEHandler)
            port = loopback_server.server_address[1]
            threading.Thread(target=loopback_server.serve_forever, daemon=True).start()
            loopback_url = f"http://127.0.0.1:{port}/v1"
            llm_mode = "LOCAL_SSE_LOOPBACK"

    try:
        frantic_report = await run_frantic_caller_suite()
        rollback_report = await evaluate_rollback_accuracy(
            num_trials=tts_trials if live_tts else 60,
            load_pipeline=live_tts,
        )
        latency_report = await measure_turnaround_latency(
            trials=15,
            use_remote_llm=live_llm,
            primary_url=loopback_url,
        )
    finally:
        if loopback_server is not None:
            loopback_server.shutdown()
            loopback_server.server_close()

    gates = {
        "L_stop_p95_le_150ms": frantic_report.stop_p95_ms <= 150.0,
        "FIRR_ge_90pct": frantic_report.firr_pct >= 90.0,
        "RAA_ge_96pct": rollback_report.raa_within_one_pct >= 96.0,
        "MCRS_ge_88pct": frantic_report.mcrs_pct >= 88.0,
        "E2E_turnaround_p95_le_300ms": latency_report["turnaround_p95_ms"] <= 300.0,
        "recovery_6s_ttl_passed": frantic_report.recovery_passed,
    }

    summary = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "llm_mode": llm_mode,
        "tts_backend": rollback_report.backend,
        "all_gates_passed": all(gates.values()),
        "gates": gates,
        "frantic_caller": asdict(frantic_report),
        "rollback_accuracy": asdict(rollback_report),
        "turnaround_latency": latency_report,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "fdb_report.json"
    html_path = reports_dir / "fdb_report.html"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    html_path.write_text(_render_html(summary), encoding="utf-8")
    return summary


def _render_html(summary: dict[str, Any]) -> str:
    rows = "".join(
        f"<tr><td>{k}</td><td style='color:{'#10b981' if v else '#ef4444'}'>{'PASS' if v else 'FAIL'}</td></tr>"
        for k, v in summary["gates"].items()
    )
    fc = summary["frantic_caller"]
    rb = summary["rollback_accuracy"]
    lt = summary["turnaround_latency"]
    return f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Full-Duplex-Bench Report</title>
<style>body{{font-family:monospace;background:#090a0c;color:#e4e4e7;padding:24px}}table{{border-collapse:collapse;width:100%;max-width:720px;margin-top:16px}}td,th{{border:1px solid #27272a;padding:8px;text-align:left}}</style>
</head>
<body>
<h1>Full-Duplex Multimodal Agent Benchmark Report</h1>
<p>Generated: {summary['timestamp_utc']} | Overall: <strong>{'PASS' if summary['all_gates_passed'] else 'FAIL'}</strong></p>
<table>
  <tr><th>Metric Gate</th><th>Status</th></tr>
  {rows}
</table>
<h2>Measured Metrics</h2>
<ul>
  <li>L_stop P50 / P95: {fc['stop_p50_ms']} ms / {fc['stop_p95_ms']} ms</li>
  <li>FIRR (False Interruption Rejection Rate): {fc['firr_pct']}% ({fc['true_backchannels_bypassed']}/{fc['total_backchannel_noise_events']})</li>
  <li>RAA (Rollback Alignment Accuracy +/-1 word): {rb['raa_within_one_pct']}% (Exact: {rb['raa_exact_pct']}%)</li>
  <li>MCRS (Multi-Context Retention Score): {fc['mcrs_pct']}% ({fc['multi_context_passed']}/{fc['multi_context_trials']})</li>
  <li>Turnaround P50 / P95: {lt['turnaround_p50_ms']} ms / {lt['turnaround_p95_ms']} ms</li>
</ul>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Full-Duplex-Bench suite.")
    parser.add_argument("--live-llm", action="store_true", help="Stream via VLLM_BASE_URL or LOCAL_SSE_LOOPBACK.")
    parser.add_argument("--live-tts", action="store_true", help="Use neural OpenVINO/Kokoro TTS weights.")
    parser.add_argument("--tts-trials", type=int, default=10)
    args = parser.parse_args()
    result = asyncio.run(
        run_all_benchmarks(
            live_llm=args.live_llm,
            live_tts=args.live_tts,
            tts_trials=args.tts_trials,
        )
    )
    print(json.dumps(result, indent=2))
    if not result["all_gates_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
