"""Download and verify open-access Hugging Face turn-taking, backchannel, and disfluency corpora.

All cached files remain bounded inside `MYCOM/.cache/hf_datasets` without altering
global `HF_HOME` credentials, and gated or deprecated repositories are logged
honestly in `training/artifacts/dataset_manifests.json`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = PROJECT_ROOT / ".cache" / "hf_datasets"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "training" / "artifacts"


@dataclass(frozen=True)
class OpenHFArtifact:
    key: str
    repo_id: str
    filename: str
    approx_mb: float
    target_use: str
    repo_type: str = "dataset"


VERIFIED_OPEN_HF_ARTIFACTS: tuple[OpenHFArtifact, ...] = (
    OpenHFArtifact(
        key="fdb_v15_user_backchannel",
        repo_id="zhaochenyang20/full-duplex-bench",
        filename="v1.5/user_backchannel.zip",
        approx_mb=22.11,
        target_use="Backchannel bypass vs. main turn audio & timestamps (FDB v1.5)",
    ),
    OpenHFArtifact(
        key="fdb_v15_background_speech",
        repo_id="zhaochenyang20/full-duplex-bench",
        filename="v1.5/background_speech.zip",
        approx_mb=23.51,
        target_use="Ambient / side-background speech rejection (FDB v1.5)",
    ),
    OpenHFArtifact(
        key="fdb_v15_talking_to_other",
        repo_id="zhaochenyang20/full-duplex-bench",
        filename="v1.5/talking_to_other.zip",
        approx_mb=27.37,
        target_use="Third-party / side-conversation speech rejection (FDB v1.5)",
    ),
    OpenHFArtifact(
        key="disfluency_speech_val",
        repo_id="amaai-lab/DisfluencySpeech",
        filename="data/validation-00000-of-00001.parquet",
        approx_mb=70.76,
        target_use="Real human filled pauses ({F}), self-repairs ({D}), and terminal utterances",
    ),
    OpenHFArtifact(
        key="candor_turntaking_annotations",
        repo_id="hirotakahiraki/candor-turntaking-annotations",
        filename="data/train-00000-of-00001.parquet",
        approx_mb=34.41,
        target_use="172k CANDOR conversational turn texts, silence_after_ms & overlap statistics",
    ),
)

REFERENCE_PROBE_REPOS: tuple[tuple[str, str], ...] = (
    ("mundo-ai/turn-benchmark-dev", "TurnBench gated dev split check"),
    ("betterup/candor-full-duplex-bench", "BetterUp gated CANDOR FDB check"),
    ("anyreach-ai/dualturn-switchboard-turn-taking", "Switchboard turn-taking repo availability check"),
)


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024.0 * 1024.0)


def _find_cached_file(cache_dir: Path, repo_id: str, filename: str) -> Path | None:
    repo_slug = f"datasets--{repo_id.replace('/', '--')}"
    snap_root = cache_dir / repo_slug / "snapshots"
    if not snap_root.exists():
        return None
    rel = Path(filename)
    for snap in snap_root.iterdir():
        if snap.is_dir():
            candidate = snap / rel
            if candidate.exists() and candidate.is_file():
                return candidate
    return None


def download_and_build_manifests(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    pull_hf_hub: bool = False,
    max_cache_mb: float = 200.0,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict[str, Any]:
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi() if pull_hf_hub else None
    artifacts_out: dict[str, dict[str, Any]] = {}

    for item in VERIFIED_OPEN_HF_ARTIFACTS:
        existing = _find_cached_file(cache_dir, item.repo_id, item.filename)
        entry: dict[str, Any] = {
            "repo_id": item.repo_id,
            "filename": item.filename,
            "approx_mb": item.approx_mb,
            "target_use": item.target_use,
            "local_path": str(existing) if existing else None,
            "status": "CACHED" if existing else "NOT_CACHED",
            "hub_verified": bool(existing),
        }

        if existing is not None:
            entry["actual_mb"] = round(existing.stat().st_size / (1024.0 * 1024.0), 2)
            artifacts_out[item.key] = entry
            continue

        if pull_hf_hub:
            current_mb = _dir_size_mb(cache_dir)
            if current_mb + item.approx_mb > max_cache_mb:
                entry["status"] = "SKIPPED_CACHE_CAP"
                entry["note"] = (
                    f"Skipping download to protect {max_cache_mb:.1f} MB cache cap "
                    f"(current={current_mb:.2f} MB, item={item.approx_mb:.2f} MB)"
                )
            else:
                try:
                    downloaded = Path(
                        hf_hub_download(
                            repo_id=item.repo_id,
                            filename=item.filename,
                            repo_type=item.repo_type,
                            cache_dir=str(cache_dir),
                        )
                    )
                    entry["local_path"] = str(downloaded)
                    entry["actual_mb"] = round(downloaded.stat().st_size / (1024.0 * 1024.0), 2)
                    entry["status"] = "DOWNLOADED"
                    entry["hub_verified"] = True
                except Exception as exc:
                    entry["status"] = "DOWNLOAD_ERROR"
                    entry["error"] = f"{type(exc).__name__}: {exc}"

        artifacts_out[item.key] = entry

    gated_or_unavailable: dict[str, dict[str, Any]] = {}
    if api is not None:
        for repo_id, note in REFERENCE_PROBE_REPOS:
            try:
                info = api.dataset_info(repo_id=repo_id)
                gated_or_unavailable[repo_id] = {
                    "status": "GATED" if getattr(info, "gated", False) else "AVAILABLE",
                    "gated": bool(getattr(info, "gated", False)),
                    "note": note,
                }
            except Exception as exc:
                msg = str(exc)
                status = "403_GATED" if "403" in msg or "gated" in msg.lower() else "404_OR_UNAVAILABLE"
                gated_or_unavailable[repo_id] = {
                    "status": status,
                    "note": note,
                    "error": f"{type(exc).__name__}",
                }

    total_cache_mb = round(_dir_size_mb(cache_dir), 2)
    payload: dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "max_cache_mb": max_cache_mb,
        "total_cache_mb": total_cache_mb,
        "within_cache_cap": total_cache_mb <= max_cache_mb,
        "artifacts": artifacts_out,
        "reference_repo_status": gated_or_unavailable,
    }
    manifest_path = output_dir / "dataset_manifests.json"
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Download bounded open HF turn-taking & disfluency datasets")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--pull-hf-hub", action="store_true", help="Download missing open HF dataset artifacts")
    parser.add_argument("--max-cache-mb", type=float, default=200.0, help="Hard disk budget inside MYCOM/.cache")
    args = parser.parse_args()

    payload = download_and_build_manifests(
        output_dir=args.output_dir,
        pull_hf_hub=args.pull_hf_hub,
        max_cache_mb=args.max_cache_mb,
        cache_dir=args.cache_dir,
    )
    print(
        json.dumps(
            {
                "total_cache_mb": payload["total_cache_mb"],
                "max_cache_mb": payload["max_cache_mb"],
                "statuses": {k: v["status"] for k, v in payload["artifacts"].items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
