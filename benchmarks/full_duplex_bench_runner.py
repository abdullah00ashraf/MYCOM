"""Full-Duplex-Bench (FDB) evaluation suite runner generating JSON and HTML reports."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.frantic_caller_simulator import run_frantic_caller_suite
from benchmarks.rollback_accuracy_eval import evaluate_rollback_accuracy
from services.agent_core.main import CallingAgentSession


async def measure_turnaround_latency(trials: int = 15) -> dict[str, Any]:
    """Measures real end-to-end conversational turnaround with speculative pause prefetching."""
    session = CallingAgentSession(session_id="bench_latency")
    await session.start()
    latencies_ms: list[float] = []
    cache_hits = 0

    try:
        for i in range(trials):
            prompt = f"Check server alpha status batch {i}"
            # Simulate THINKING_PAUSE speculative prefetch before END_OF_TURN
            await session.reconciler.reconcile(session.dag, "", prompt)
            await session.speculative.start_prefetch(session.store, session.dag, prompt)
            await asyncio.sleep(0.025)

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
        "speculative_cache_hits": cache_hits,
        "turnaround_p50_ms": round(float(np.percentile(latencies_ms, 50)), 3),
        "turnaround_p95_ms": round(float(np.percentile(latencies_ms, 95)), 3),
    }


async def run_all_benchmarks(reports_dir: Path = Path("benchmarks/reports")) -> dict[str, Any]:
    frantic_report = await run_frantic_caller_suite()
    rollback_report = await evaluate_rollback_accuracy(num_trials=60)
    latency_report = await measure_turnaround_latency(trials=15)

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
    result = asyncio.run(run_all_benchmarks())
    print(json.dumps(result, indent=2))
    if not result["all_gates_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
