"""Checkpointed, thermally safe overnight automation runner for MYCOM Phase 2."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Callable
from urllib.request import Request, urlopen

import psutil

from automation.preflight import PROJECT_ROOT, run_preflight


DEFAULT_SAFE_ENV_OVERRIDES: dict[str, str] = {
    "INFERENCE_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "2",
    "TORCH_NUM_THREADS": "2",
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    "PLAYWRIGHT_BROWSERS_PATH": str(PROJECT_ROOT / ".cache" / "ms-playwright"),
}


@dataclass
class StageSpec:
    name: str
    description: str
    command: list[str]
    cwd: Path = PROJECT_ROOT
    env_extra: dict[str, str] = field(default_factory=dict)
    heavy_thermal: bool = True
    min_free_ram_gb: float = 1.5
    max_minutes: float = 12.0
    gate_fn: Callable[[], str | None] | None = None
    post_hook: Callable[[], None] | None = None


@dataclass
class StageResult:
    name: str
    status: str  # PASS | FAIL | BLOCKED_ENV | SKIPPED
    duration_sec: float
    exit_code: int | None
    log_path: str
    note: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


def _kill_process_tree(pid: int) -> None:
    try:
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
        for child in children:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        parent.kill()
    except psutil.NoSuchProcess:
        pass


def _unload_ollama_models(models: list[str] = ("llama3.2:3b", "gemma2:latest")) -> None:
    """Requests Ollama to unload resident weights from RAM cleanly before subsequent heavy stages."""
    for model in models:
        try:
            body = json.dumps({"model": model, "keep_alive": 0}).encode("utf-8")
            req = Request(
                "http://127.0.0.1:11434/api/generate",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=4.0):  # noqa: S310
                pass
        except Exception:
            pass


def _docker_running() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        res = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


_DOCKER_STARTED_BY_RUNNER = False


def _ensure_docker_safely(allow_autostart: bool, min_ram_gb: float = 4.5) -> str | None:
    global _DOCKER_STARTED_BY_RUNNER
    if _docker_running():
        return None
    if not allow_autostart:
        return "Docker daemon stopped (run with --allow-docker-autostart or start Docker Desktop)"
    avail_gb = psutil.virtual_memory().available / (1024**3)
    if avail_gb < min_ram_gb:
        return f"Skipping Docker Desktop autostart to protect laptop RAM ({avail_gb:.2f} GB < {min_ram_gb:.2f} GB)"
    docker_exe = Path(r"C:\Program Files\Docker\Docker\Docker Desktop.exe")
    if not docker_exe.exists():
        return "Docker Desktop executable not found at default path"
    try:
        subprocess.Popen([str(docker_exe)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        _DOCKER_STARTED_BY_RUNNER = True
    except Exception as exc:
        return f"Docker Desktop launch failed: {exc}"
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        if _docker_running():
            return None
        time.sleep(3.0)
    return "Docker Desktop did not become healthy within 90s"


def _teardown_docker_containers() -> None:
    global _DOCKER_STARTED_BY_RUNNER
    if _docker_running():
        subprocess.run(
            ["docker", "compose", "-f", str(PROJECT_ROOT / "infra" / "docker-compose.yml"), "down"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            check=False,
            timeout=45,
        )
    if _DOCKER_STARTED_BY_RUNNER:
        _DOCKER_STARTED_BY_RUNNER = False
        if shutil.which("docker"):
            subprocess.run(
                ["docker", "desktop", "stop"],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                check=False,
                timeout=30,
            )


def _ollama_gate() -> str | None:
    try:
        with urlopen("http://127.0.0.1:11434/api/tags", timeout=2.5) as resp:  # noqa: S310
            payload = json.loads(resp.read().decode("utf-8"))
        names = [m.get("name", "") for m in payload.get("models", [])]
        if any("llama3.2:3b" in n for n in names):
            return None
        return f"Ollama running but llama3.2:3b missing from loaded tags: {names}"
    except Exception:
        return "Ollama HTTP API unreachable at http://127.0.0.1:11434/api/tags"


def build_default_stages(allow_docker_autostart: bool = False) -> list[StageSpec]:
    py = str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe")
    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    npx_cmd = "npx.cmd" if os.name == "nt" else "npx"

    return [
        StageSpec(
            name="preflight",
            description="Security, secret/size hygiene, and hardware capability preflight",
            command=[py, "-m", "automation.preflight"],
            heavy_thermal=False,
            min_free_ram_gb=0.4,
            max_minutes=3.0,
        ),
        StageSpec(
            name="tts_bucket_probe",
            description="OpenVINO Kokoro CPU vs. static-bucketed Iris Xe iGPU latency & pred_dur parity probe",
            command=[py, "-m", "benchmarks.kokoro_ttfa_benchmark"],
            min_free_ram_gb=1.1,
            max_minutes=10.0,
        ),
        StageSpec(
            name="hf_dataset_sync",
            description="Bounded download (<=200 MB) of verified HF turn-taking datasets",
            command=[py, "-m", "training.download_datasets", "--pull-hf-hub", "--max-cache-mb", "200"],
            heavy_thermal=False,
            min_free_ram_gb=0.6,
            max_minutes=10.0,
        ),
        StageSpec(
            name="train_and_export_onnx",
            description="Real acoustic feature extraction, dev-calibrated training & INT8 ONNX export",
            command=[py, "-m", "training.export_onnx", "--retrain-real"],
            min_free_ram_gb=1.1,
            max_minutes=12.0,
        ),
        StageSpec(
            name="turnbench_fdb_eval",
            description="Causal TurnBench v2 (+0/+200/+500ms) & FDB/Disfluency evaluation",
            command=[py, "-m", "benchmarks.turnbench_fdb_evaluator"],
            min_free_ram_gb=1.1,
            max_minutes=12.0,
        ),
        StageSpec(
            name="loopback_duplex_bench",
            description="Baseline SSE loopback + OpenVINO Kokoro benchmark",
            command=[py, "-m", "benchmarks.full_duplex_bench_runner", "--live-llm", "--live-tts"],
            min_free_ram_gb=1.1,
            max_minutes=12.0,
        ),
        StageSpec(
            name="ollama_duplex_bench",
            description="Live full-duplex benchmark with real Ollama llama3.2:3b + OpenVINO Kokoro",
            command=[
                py,
                "-m",
                "benchmarks.full_duplex_bench_runner",
                "--live-llm",
                "--live-tts",
                "--ollama-model",
                "llama3.2:3b",
                "--output-tag",
                "ollama",
            ],
            min_free_ram_gb=1.8,
            max_minutes=15.0,
            gate_fn=_ollama_gate,
            post_hook=lambda: _unload_ollama_models(["llama3.2:3b", "gemma2:latest"]),
        ),
        StageSpec(
            name="pytest_full",
            description="Full Python unit & integration pytest suite",
            command=[py, "-m", "pytest", "-v", "tests"],
            min_free_ram_gb=1.1,
            max_minutes=10.0,
        ),
        StageSpec(
            name="web_client_qa",
            description="Next.js typecheck, Vitest, production build, and Playwright Chromium E2E",
            command=[
                "powershell" if os.name == "nt" else "sh",
                "-NoProfile" if os.name == "nt" else "-c",
                (
                    f"{npx_cmd} tsc --noEmit; if ($LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}; "
                    f"{npx_cmd} vitest run; if ($LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}; "
                    f"{npm_cmd} run build; if ($LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}; "
                    f"$env:CI='true'; {npx_cmd} playwright test --reporter=list"
                    if os.name == "nt"
                    else "npx tsc --noEmit && npx vitest run && npm run build && CI=true npx playwright test --reporter=list"
                ),
            ],
            cwd=PROJECT_ROOT / "web_client",
            min_free_ram_gb=1.1,
            max_minutes=12.0,
        ),
        StageSpec(
            name="livekit_redis_resilience",
            description="Containerized LiveKit SFU & Redis multi-worker DAG persistence probe",
            command=[py, "-m", "benchmarks.livekit_redis_resilience_eval"],
            min_free_ram_gb=3.5,
            max_minutes=10.0,
            gate_fn=lambda: _ensure_docker_safely(allow_docker_autostart),
            post_hook=_teardown_docker_containers,
        ),
    ]


class OvernightRunner:
    """Executes overnight MYCOM stages sequentially with checkpointing and hardware safety."""

    def __init__(
        self,
        stages: list[StageSpec],
        run_dir: Path,
        cooldown_sec: float = 6.0,
        dry_run: bool = False,
    ) -> None:
        self.stages = stages
        self.run_dir = run_dir
        self.logs_dir = run_dir / "logs"
        self.checkpoint_path = run_dir / "checkpoint.json"
        self.cooldown_sec = max(0.0, cooldown_sec)
        self.dry_run = dry_run
        self.results: dict[str, StageResult] = {}

    def load_checkpoint(self) -> None:
        if not self.checkpoint_path.exists():
            return
        data = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
        for name, item in data.get("stages", {}).items():
            self.results[name] = StageResult(**item)

    def _save_checkpoint(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_dir": str(self.run_dir),
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "stages": {k: asdict(v) for k, v in self.results.items()},
        }
        self.checkpoint_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _wait_ram_headroom(self, required_gb: float, wait_limit_sec: float = 20.0) -> tuple[bool, float]:
        deadline = time.monotonic() + wait_limit_sec
        while True:
            avail_gb = psutil.virtual_memory().available / (1024**3)
            if avail_gb >= required_gb:
                return True, round(avail_gb, 2)
            if time.monotonic() >= deadline:
                return False, round(avail_gb, 2)
            time.sleep(2.0)

    def run(self, only_stages: set[str] | None = None) -> dict[str, Any]:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.load_checkpoint()

        for idx, spec in enumerate(self.stages):
            if only_stages and spec.name not in only_stages:
                continue
            prev = self.results.get(spec.name)
            if prev is not None and prev.status == "PASS":
                continue

            if idx > 0 and spec.heavy_thermal and self.cooldown_sec > 0 and not self.dry_run:
                time.sleep(self.cooldown_sec)

            ok_ram, avail_gb = self._wait_ram_headroom(spec.min_free_ram_gb)
            log_file = self.logs_dir / f"{spec.name}.log"
            if not ok_ram:
                self.results[spec.name] = StageResult(
                    name=spec.name,
                    status="BLOCKED_ENV",
                    duration_sec=0.0,
                    exit_code=None,
                    log_path=str(log_file),
                    note=f"Insufficient free RAM ({avail_gb:.2f} GB < {spec.min_free_ram_gb:.2f} GB)",
                )
                self._save_checkpoint()
                continue

            if self.dry_run:
                self.results[spec.name] = StageResult(
                    name=spec.name,
                    status="SKIPPED",
                    duration_sec=0.0,
                    exit_code=0,
                    log_path=str(log_file),
                    note=f"dry_run: {' '.join(spec.command)}",
                )
                self._save_checkpoint()
                continue

            if spec.gate_fn is not None:
                gate_reason = spec.gate_fn()
                if gate_reason is not None:
                    self.results[spec.name] = StageResult(
                        name=spec.name,
                        status="BLOCKED_ENV",
                        duration_sec=0.0,
                        exit_code=None,
                        log_path=str(log_file),
                        note=gate_reason,
                    )
                    self._save_checkpoint()
                    continue

            env = {**os.environ, **DEFAULT_SAFE_ENV_OVERRIDES, **spec.env_extra}
            t0 = time.perf_counter()
            proc = subprocess.Popen(
                spec.command,
                cwd=str(spec.cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            timed_out = False
            try:
                stdout_data, _ = proc.communicate(timeout=spec.max_minutes * 60.0)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_process_tree(proc.pid)
                stdout_data, _ = proc.communicate()
            finally:
                if spec.post_hook is not None:
                    try:
                        spec.post_hook()
                    except Exception:
                        pass

            dur = round(time.perf_counter() - t0, 2)
            log_file.write_text(stdout_data or "", encoding="utf-8")

            if timed_out:
                status = "FAIL"
                note = f"Timed out after {spec.max_minutes} min (process tree terminated cleanly)"
            elif proc.returncode == 0:
                status = "PASS"
                note = "Completed cleanly"
                if spec.name == "livekit_redis_resilience":
                    lk_report = PROJECT_ROOT / "benchmarks" / "reports" / "livekit_redis_resilience.json"
                    if lk_report.exists():
                        try:
                            lk_data = json.loads(lk_report.read_text(encoding="utf-8"))
                            if lk_data.get("status") == "BLOCKED_ENV":
                                status = "BLOCKED_ENV"
                                note = str(lk_data.get("reason", "Docker environment blocked"))[:220]
                        except Exception:
                            pass
            else:
                status = "FAIL"
                note = f"Exited with code {proc.returncode}"

            self.results[spec.name] = StageResult(
                name=spec.name,
                status=status,
                duration_sec=dur,
                exit_code=proc.returncode,
                log_path=str(log_file),
                note=note,
            )
            self._save_checkpoint()

        return self._write_morning_report()

    def _write_morning_report(self) -> dict[str, Any]:
        preflight = run_preflight(root=PROJECT_ROOT)
        ordered = [self.results[s.name] for s in self.stages if s.name in self.results]
        summary = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "run_dir": str(self.run_dir),
            "preflight_passed": preflight.passed,
            "counts": {
                "pass": sum(1 for r in ordered if r.status == "PASS"),
                "fail": sum(1 for r in ordered if r.status == "FAIL"),
                "blocked_env": sum(1 for r in ordered if r.status == "BLOCKED_ENV"),
                "skipped": sum(1 for r in ordered if r.status == "SKIPPED"),
            },
            "stages": [asdict(r) for r in ordered],
        }
        (self.run_dir / "morning_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        lines = [
            "# MYCOM Overnight Automation Report",
            "",
            f"- **Generated (UTC):** {summary['timestamp_utc']}",
            f"- **Run Directory:** `{self.run_dir}`",
            f"- **Pre-Flight Security & Size Gate:** {'PASS' if preflight.passed else 'FAIL'}",
            f"- **Counts:** `{summary['counts']['pass']} PASS` · `{summary['counts']['fail']} FAIL` · `{summary['counts']['blocked_env']} BLOCKED_ENV` · `{summary['counts']['skipped']} SKIPPED`",
            "",
            "| Stage | Status | Duration (s) | Exit Code | Notes |",
            "| :--- | :--- | :---: | :---: | :--- |",
        ]
        for r in ordered:
            lines.append(
                f"| `{r.name}` | **{r.status}** | `{r.duration_sec}` | `{r.exit_code}` | {r.note} |"
            )

        md_text = "\n".join(lines) + "\n"
        (self.run_dir / "morning_report.md").write_text(md_text, encoding="utf-8")
        latest_md = PROJECT_ROOT / "audit_artifacts" / "overnight" / "latest_morning_report.md"
        latest_md.parent.mkdir(parents=True, exist_ok=True)
        latest_md.write_text(md_text, encoding="utf-8")
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MYCOM Phase 2 overnight automation pipeline.")
    parser.add_argument("--run-id", type=str, default=time.strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--resume", type=str, default=None, help="Existing run_id under audit_artifacts/overnight/")
    parser.add_argument("--stages", type=str, default="", help="Comma-separated subset of stages")
    parser.add_argument("--cooldown-sec", type=float, default=6.0)
    parser.add_argument("--allow-docker-autostart", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_id = args.resume or args.run_id
    run_dir = PROJECT_ROOT / "audit_artifacts" / "overnight" / run_id
    only = {s.strip() for s in args.stages.split(",") if s.strip()} or None
    stages = build_default_stages(allow_docker_autostart=args.allow_docker_autostart)

    runner = OvernightRunner(
        stages=stages,
        run_dir=run_dir,
        cooldown_sec=args.cooldown_sec,
        dry_run=args.dry_run,
    )
    summary = runner.run(only_stages=only)
    print(json.dumps(summary, indent=2))
    if summary["counts"]["fail"] > 0 or not summary["preflight_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
