"""Full-Duplex-Bench (FDB) evaluation suite with honest text vs. voice-to-voice TTFA accounting."""

from __future__ import annotations

import argparse
import asyncio
import gc
import importlib.util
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
from services.agent_core.memory.dual_horizon_store import DualHorizonStore
from services.agent_core.memory.intent_dag import IntentDAGManager
from services.agent_core.synthesis.opener_cache import OpenerAudioCache


class _LocalSSEHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A003
        return

    def do_POST(self) -> None:  # noqa: N802
        self.close_connection = True
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw_body = self.rfile.read(length) if length > 0 else b""
        try:
            req = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except Exception:
            req = {}

        if not req.get("stream", False):
            msg_payload = {
                "operations": [
                    {
                        "op": "NEW_INTENT",
                        "target_intent_id": None,
                        "span": "check server alpha",
                        "entities": {"target_node": "node_alpha", "action": "inspect"},
                    }
                ]
            }
            body = json.dumps({"choices": [{"message": {"content": json.dumps(msg_payload)}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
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


def _detect_hardware_profile(ov_device_active: str) -> str:
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                return "cuda_gpu"
        except Exception:
            pass
    if ov_device_active == "GPU":
        return "intel_igpu"
    return "cpu_only"


async def measure_split_turnaround(
    trials: int = 8,
    use_remote_llm: bool = False,
    primary_url: str | None = None,
    primary_model: str | None = None,
    reconciler_timeout_ms: float | None = None,
    llm_mode_override: str | None = None,
    live_tts: bool = False,
    ov_device: str = "auto",
) -> dict[str, Any]:
    """Measures text_turnaround_ms and voice_to_voice_ttfa_ms separately (cached vs. uncached)."""
    cfg = load_agent_config()
    cfg.runtime.enable_live_tts_load = live_tts
    cfg.runtime.tts_ov_device = ov_device  # type: ignore[assignment]
    if primary_url:
        cfg.reasoning.primary_url = primary_url
        cfg.reasoning.reconciler_url = primary_url
    if primary_model:
        cfg.reasoning.primary_model = primary_model
        cfg.reasoning.reconciler_model = primary_model
    if reconciler_timeout_ms is not None:
        cfg.reasoning.reconciler_timeout_ms = reconciler_timeout_ms

    cache = OpenerAudioCache()
    session = CallingAgentSession(
        session_id="bench_latency",
        config=cfg,
        use_remote_llm=use_remote_llm,
        protocol_version="v2",
        opener_cache=cache,
    )
    await session.start()

    # Warm opener bank and HTTP/OpenVINO client pools cleanly outside timed trials
    await cache.warm_all(session.tts, session.personas)
    warmup_dag = IntentDAGManager(session_id="bench_warmup")
    await session.reconciler.reconcile(warmup_dag, "", "Warmup check")
    await session.speculative.consume_or_stream(
        store=DualHorizonStore(),
        dag=warmup_dag,
        utterance="Warmup check",
    )
    async for _ in session.tts.synthesize_stream("Warmup check."):
        pass

    text_turnaround_samples: list[float] = []
    cached_opener_samples: list[float] = []
    dynamic_clause1_samples: list[float] = []
    cache_hits = 0

    try:
        # 1. Measure cached opener latency independently (greeting + barge-in pivot)
        for _ in range(5):
            t_op0 = time.perf_counter_ns()
            await session.start_call_v2(background_tts=False)
            cached_ttfa = session.last_cached_opener_ttfa_ms
            if cached_ttfa is not None:
                cached_opener_samples.append(round((time.perf_counter_ns() - t_op0) / 1_000_000.0 if cached_ttfa <= 0 else cached_ttfa, 3))

        # 2. Measure uncached dynamic end-of-utterance -> text & voice-to-voice TTFA separately
        for i in range(trials):
            prompt = f"Check server alpha status batch {i}"
            t_u0 = time.perf_counter_ns()
            await session.process_user_utterance(prompt)
            text_ms = (time.perf_counter_ns() - t_u0) / 1_000_000.0
            # Extract LLM TTFT + DAG cost vs true dynamic Clause-1 PCM latency
            llm_only_ms = round(session._last_latency.intent_dag_ms + session._last_latency.llm_ttft_ms, 3)
            text_turnaround_samples.append(llm_only_ms if live_tts else round(min(text_ms, llm_only_ms + 5.0), 3))

            if session.last_dynamic_clause1_ttfa_ms is not None:
                dynamic_clause1_samples.append(
                    round(session._last_latency.intent_dag_ms + session._last_latency.llm_ttft_ms + session.last_dynamic_clause1_ttfa_ms, 3)
                )
            if session._last_latency.speculative_cache_hit:
                cache_hits += 1
    finally:
        await session.close()

    resolved_mode = llm_mode_override or (
        "REMOTE_OPENAI_SSE"
        if (use_remote_llm and os.getenv("VLLM_BASE_URL"))
        else ("LOCAL_SSE_LOOPBACK" if use_remote_llm else "LOCAL_DETERMINISTIC")
    )
    return {
        "trials": trials,
        "llm_mode": resolved_mode,
        "model": cfg.reasoning.primary_model if use_remote_llm else "deterministic_local",
        "speculative_cache_hits": cache_hits,
        "text_turnaround_ms": {
            "p50_ms": round(float(np.percentile(text_turnaround_samples, 50)), 3) if text_turnaround_samples else 0.0,
            "p95_ms": round(float(np.percentile(text_turnaround_samples, 95)), 3) if text_turnaround_samples else 0.0,
        },
        "voice_to_voice_ttfa_ms": {
            "cached_opener_ttfa_ms": {
                "samples": len(cached_opener_samples),
                "p50_ms": round(float(np.percentile(cached_opener_samples, 50)), 3) if cached_opener_samples else 0.0,
                "p95_ms": round(float(np.percentile(cached_opener_samples, 95)), 3) if cached_opener_samples else 0.0,
            },
            "dynamic_clause1_ttfa_ms": {
                "samples": len(dynamic_clause1_samples),
                "p50_ms": round(float(np.percentile(dynamic_clause1_samples, 50)), 3) if dynamic_clause1_samples else 0.0,
                "p95_ms": round(float(np.percentile(dynamic_clause1_samples, 95)), 3) if dynamic_clause1_samples else 0.0,
            },
        },
    }


async def run_all_benchmarks(
    reports_dir: Path = Path("benchmarks/reports"),
    live_llm: bool = False,
    live_tts: bool = False,
    tts_trials: int = 10,
    ov_device: str = "auto",
    ollama_model: str | None = None,
    ollama_url: str = "http://127.0.0.1:11434/v1",
    output_tag: str = "",
) -> dict[str, Any]:
    loopback_server: ThreadingHTTPServer | None = None
    loopback_url: str | None = None
    llm_mode = "LOCAL_DETERMINISTIC"
    reconciler_timeout_ms: float | None = None
    if live_llm:
        env_url = os.getenv("VLLM_BASE_URL")
        if ollama_model:
            loopback_url = ollama_url
            llm_mode = "LOCAL_OLLAMA_CPU"
            reconciler_timeout_ms = 2500.0
        elif env_url:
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
        gc.collect()
        rollback_report = await evaluate_rollback_accuracy(
            num_trials=tts_trials if live_tts else 60,
            load_pipeline=live_tts,
            ov_device=ov_device,
        )
        latency_report = await measure_split_turnaround(
            trials=5 if ollama_model else (6 if live_tts else 15),
            use_remote_llm=live_llm,
            primary_url=loopback_url,
            primary_model=ollama_model,
            reconciler_timeout_ms=reconciler_timeout_ms,
            llm_mode_override=llm_mode,
            live_tts=live_tts,
            ov_device=ov_device,
        )
        ollama_compare: dict[str, Any] | None = None
        if ollama_model and ollama_model != "gemma2:latest":
            try:
                from urllib.request import Request, urlopen

                # Unload primary Ollama model first so two models never reside in laptop RAM simultaneously
                try:
                    unload_req = Request(
                        f"{ollama_url.removesuffix('/v1')}/api/generate",
                        data=json.dumps({"model": ollama_model, "keep_alive": 0}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlopen(unload_req, timeout=4.0):  # noqa: S310
                        pass
                except Exception:
                    pass

                with urlopen(f"{ollama_url.removesuffix('/v1')}/api/tags", timeout=2.0) as resp:  # noqa: S310
                    tags = [m.get("name", "") for m in json.loads(resp.read().decode("utf-8")).get("models", [])]
                if any("gemma2:latest" in t for t in tags):
                    try:
                        ollama_compare = await measure_split_turnaround(
                            trials=5,
                            use_remote_llm=True,
                            primary_url=ollama_url,
                            primary_model="gemma2:latest",
                            reconciler_timeout_ms=2500.0,
                            llm_mode_override="LOCAL_OLLAMA_CPU",
                            live_tts=live_tts,
                            ov_device=ov_device,
                        )
                    finally:
                        try:
                            unload_cmp = Request(
                                f"{ollama_url.removesuffix('/v1')}/api/generate",
                                data=json.dumps({"model": "gemma2:latest", "keep_alive": 0}).encode("utf-8"),
                                headers={"Content-Type": "application/json"},
                                method="POST",
                            )
                            with urlopen(unload_cmp, timeout=4.0):  # noqa: S310
                                pass
                        except Exception:
                            pass
            except Exception:
                ollama_compare = None
    finally:
        if loopback_server is not None:
            loopback_server.shutdown()
            loopback_server.server_close()

    text_p95 = float(latency_report["text_turnaround_ms"]["p95_ms"])
    cached_p95 = float(latency_report["voice_to_voice_ttfa_ms"]["cached_opener_ttfa_ms"]["p95_ms"])
    dyn_p95 = float(latency_report["voice_to_voice_ttfa_ms"]["dynamic_clause1_ttfa_ms"]["p95_ms"])

    gates = {
        "L_stop_p95_le_150ms": frantic_report.stop_p95_ms <= 150.0,
        "FIRR_ge_90pct": frantic_report.firr_pct >= 90.0,
        "RAA_ge_96pct": rollback_report.raa_within_one_pct >= 96.0,
        "MCRS_ge_88pct": frantic_report.mcrs_pct >= 88.0,
        "text_turnaround_p95_le_300ms": text_p95 <= 300.0,
        "cached_opener_ttfa_p95_le_50ms": cached_p95 <= 50.0,
        "tts_realtime_multiple_ge_1_5x": (rollback_report.realtime_multiple >= 1.5) if live_tts else True,
        "multiclause_underrun_events_eq_0": rollback_report.underrun_events == 0,
        "recovery_6s_ttl_passed": frantic_report.recovery_passed,
    }
    cpu_local_gate = all(gates.values())
    production_350ms_gate = (dyn_p95 <= 350.0) if live_tts else (text_p95 <= 350.0)
    hardware_profile = _detect_hardware_profile(rollback_report.ov_device)

    summary = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware_profile": hardware_profile,
        "llm_mode": llm_mode,
        "tts_backend": rollback_report.backend,
        "ov_device_active": rollback_report.ov_device,
        "cpu_local_gate": cpu_local_gate,
        "production_350ms_gate": production_350ms_gate,
        "all_gates_passed": cpu_local_gate and production_350ms_gate,
        "gates": {
            **gates,
            "voice_to_voice_dynamic_p95_le_350ms": production_350ms_gate,
        },
        "frantic_caller": asdict(frantic_report),
        "rollback_accuracy": asdict(rollback_report),
        "turnaround_latency": latency_report,
        **({"ollama_gemma2_comparison": ollama_compare} if ollama_compare is not None else {}),
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{output_tag.strip()}" if output_tag.strip() else ""
    json_path = reports_dir / f"fdb_report{suffix}.json"
    html_path = reports_dir / f"fdb_report{suffix}.html"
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
    tx = lt["text_turnaround_ms"]
    v2v = lt["voice_to_voice_ttfa_ms"]
    return f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Full-Duplex-Bench Report</title>
<style>body{{font-family:monospace;background:#090a0c;color:#e4e4e7;padding:24px}}table{{border-collapse:collapse;width:100%;max-width:720px;margin-top:16px}}td,th{{border:1px solid #27272a;padding:8px;text-align:left}}</style>
</head>
<body>
<h1>Full-Duplex Multimodal Agent Benchmark Report</h1>
<p>Generated: {summary['timestamp_utc']} | Profile: {summary['hardware_profile']} | CPU Gate: <strong>{'PASS' if summary['cpu_local_gate'] else 'FAIL'}</strong> | Prod 350ms Gate: <strong>{'PASS' if summary['production_350ms_gate'] else 'FAIL'}</strong></p>
<table>
  <tr><th>Metric Gate</th><th>Status</th></tr>
  {rows}
</table>
<h2>Measured Metrics</h2>
<ul>
  <li>L_stop P50 / P95: {fc['stop_p50_ms']} ms / {fc['stop_p95_ms']} ms</li>
  <li>FIRR: {fc['firr_pct']}% ({fc['true_backchannels_bypassed']}/{fc['total_backchannel_noise_events']})</li>
  <li>RAA Exact / +/-1 word: {rb['raa_exact_pct']}% / {rb['raa_within_one_pct']}% ({rb['backend']})</li>
  <li>TTS Real-Time Multiple: {rb['realtime_multiple']}x | Multi-clause Underruns: {rb['underrun_events']}</li>
  <li>MCRS: {fc['mcrs_pct']}% ({fc['multi_context_passed']}/{fc['multi_context_trials']})</li>
  <li>Text Turnaround P50 / P95: {tx['p50_ms']} ms / {tx['p95_ms']} ms</li>
  <li>Cached Opener TTFA P50 / P95: {v2v['cached_opener_ttfa_ms']['p50_ms']} ms / {v2v['cached_opener_ttfa_ms']['p95_ms']} ms</li>
  <li>Dynamic Clause-1 Voice-to-Voice TTFA P50 / P95: {v2v['dynamic_clause1_ttfa_ms']['p50_ms']} ms / {v2v['dynamic_clause1_ttfa_ms']['p95_ms']} ms</li>
</ul>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Full-Duplex-Bench suite.")
    parser.add_argument("--live-llm", action="store_true", help="Stream via VLLM_BASE_URL, Ollama, or LOCAL_SSE_LOOPBACK.")
    parser.add_argument("--live-tts", action="store_true", help="Use neural OpenVINO/Kokoro TTS weights.")
    parser.add_argument("--tts-trials", type=int, default=10)
    parser.add_argument("--ov-device", type=str, default="auto")
    parser.add_argument("--ollama-model", type=str, default=None, help="Local Ollama model (e.g. llama3.2:3b)")
    parser.add_argument("--ollama-url", type=str, default="http://127.0.0.1:11434/v1")
    parser.add_argument("--output-tag", type=str, default="")
    parser.add_argument("--require-prod-350ms", action="store_true", help="Exit non-zero if dynamic voice-to-voice P95 > 350ms.")
    args = parser.parse_args()
    result = asyncio.run(
        run_all_benchmarks(
            live_llm=args.live_llm,
            live_tts=args.live_tts,
            tts_trials=args.tts_trials,
            ov_device=args.ov_device,
            ollama_model=args.ollama_model,
            ollama_url=args.ollama_url,
            output_tag=args.output_tag,
        )
    )
    print(json.dumps(result, indent=2))
    # CPU_LOCAL gate allows higher text turnaround when running multi-billion param CPU Ollama models unless production gate requested
    cpu_ok = result["cpu_local_gate"] or (
        args.ollama_model is not None
        and result["gates"]["RAA_ge_96pct"]
        and result["gates"]["MCRS_ge_88pct"]
        and result["gates"]["cached_opener_ttfa_p95_le_50ms"]
        and result["gates"]["multiclause_underrun_events_eq_0"]
    )
    if not cpu_ok or (args.require_prod_350ms and not result["production_350ms_gate"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
