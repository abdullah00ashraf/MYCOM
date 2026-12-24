"""Pre-flight workspace security, size, and hardware capability verifier for MYCOM."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any
from urllib.request import urlopen

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAX_TRACKED_FILE_BYTES = 50 * 1024 * 1024

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("google_api_key", re.compile(r"\bAIzaSy[0-9A-Za-z_-]{20,}\b")),
    ("openai_secret_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("xai_api_key", re.compile(r"\bxai-[A-Za-z0-9]{20,}\b")),
)

_SKIP_DIR_PARTS = {
    ".git",
    ".venv",
    ".cache",
    ".pytest_cache",
    "node_modules",
    ".next",
    "playwright-report",
    "test-results",
    "__pycache__",
}


@dataclass(frozen=True)
class CapabilityReport:
    timestamp_utc: str
    workspace_root: str
    cpu_count: int
    total_ram_gb: float
    available_ram_gb: float
    free_disk_gb: float
    nvidia_gpu: str | None
    docker_cli_present: bool
    docker_daemon_running: bool
    ollama_running: bool
    ollama_models: list[str]
    hf_authenticated_user: str | None
    livekit_sdk_installed: bool
    redis_pkg_installed: bool
    hf_cache_mb: float
    oversized_files: list[dict[str, Any]]
    secret_hits: list[dict[str, Any]]
    gitignore_ok: bool
    passed: bool


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return round(total / (1024 * 1024), 2)


def _check_docker_daemon() -> tuple[bool, bool]:
    if not shutil.which("docker"):
        return False, False
    try:
        proc = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return True, proc.returncode == 0
    except Exception:
        return True, False


def _check_ollama(url: str = "http://127.0.0.1:11434/api/tags") -> tuple[bool, list[str]]:
    try:
        with urlopen(url, timeout=2.5) as resp:  # noqa: S310
            payload = json.loads(resp.read().decode("utf-8"))
        models = [str(m.get("name")) for m in payload.get("models", []) if m.get("name")]
        return True, models
    except Exception:
        return False, []


def _check_hf_auth() -> str | None:
    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]

        info = HfApi().whoami()
        name = info.get("name") or info.get("fullname")
        return str(name) if name else None
    except Exception:
        return None


def _scan_workspace_hygiene(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    oversized: list[dict[str, Any]] = []
    secret_hits: list[dict[str, Any]] = []

    gi_path = root / ".gitignore"
    gi_text = gi_path.read_text(encoding="utf-8", errors="ignore") if gi_path.exists() else ""
    required_ignores = (".cache/", ".venv/", "audit_artifacts/deploy_receipts/")
    gitignore_ok = all(pat in gi_text for pat in required_ignores)

    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in _SKIP_DIR_PARTS for part in rel.parts):
            continue
        rel_posix = rel.as_posix()
        if rel_posix.startswith("audit_artifacts/deploy_receipts/"):
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue

        if size > MAX_TRACKED_FILE_BYTES:
            oversized.append({"path": rel_posix, "size_mb": round(size / (1024 * 1024), 2)})

        if size <= 1_000_000 and path.suffix.lower() in {
            ".py",
            ".ts",
            ".tsx",
            ".js",
            ".json",
            ".yaml",
            ".yml",
            ".md",
            ".env",
            ".txt",
        }:
            # Skip automated security tests that intentionally contain synthetic prefix test fixtures
            if rel_posix.startswith("tests/") or rel_posix.startswith("audit_artifacts/"):
                continue
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for label, pat in _SECRET_PATTERNS:
                if pat.search(content):
                    secret_hits.append({"path": rel_posix, "pattern": label})
    return oversized, secret_hits, gitignore_ok


def run_preflight(root: Path = PROJECT_ROOT, output_path: Path | None = None) -> CapabilityReport:
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(str(root))
    docker_cli, docker_up = _check_docker_daemon()
    ollama_up, ollama_models = _check_ollama()
    oversized, secret_hits, gitignore_ok = _scan_workspace_hygiene(root)

    nvidia_gpu: str | None = None
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                nvidia_gpu = res.stdout.strip().splitlines()[0].strip()
        except Exception:
            nvidia_gpu = None

    passed = len(oversized) == 0 and len(secret_hits) == 0 and gitignore_ok
    report = CapabilityReport(
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        workspace_root=str(root),
        cpu_count=int(psutil.cpu_count(logical=True) or 1),
        total_ram_gb=round(vm.total / (1024**3), 2),
        available_ram_gb=round(vm.available / (1024**3), 2),
        free_disk_gb=round(disk.free / (1024**3), 2),
        nvidia_gpu=nvidia_gpu,
        docker_cli_present=docker_cli,
        docker_daemon_running=docker_up,
        ollama_running=ollama_up,
        ollama_models=ollama_models,
        hf_authenticated_user=_check_hf_auth(),
        livekit_sdk_installed=importlib.util.find_spec("livekit") is not None,
        redis_pkg_installed=importlib.util.find_spec("redis") is not None,
        hf_cache_mb=_dir_size_mb(root / ".cache" / "hf_datasets"),
        oversized_files=oversized,
        secret_hits=secret_hits,
        gitignore_ok=gitignore_ok,
        passed=passed,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MYCOM preflight hygiene and capability checks.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "audit_artifacts" / "preflight_capabilities.json",
    )
    parser.add_argument("--ci", action="store_true", help="Exit cleanly with hygiene verification in CI.")
    args = parser.parse_args()
    report = run_preflight(output_path=args.output)
    print(json.dumps(asdict(report), indent=2))
    if not report.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
