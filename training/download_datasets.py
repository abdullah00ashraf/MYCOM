"""Downloads or inspects metadata for CANDOR, Switchboard, Fisher, and Full-Duplex-Bench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DATASET_CATALOG: dict[str, dict[str, Any]] = {
    "candor": {
        "name": "CANDOR Corpus (1,650h Dyadic Multimodal Video Calls)",
        "hf_repo": "stanford-oval/candor-sample",
        "official_url": "https://betterup-ai.github.io/candor/",
        "target_use": "Audio prosody + facial landmarks + backchannel/nod turn labels",
    },
    "switchboard": {
        "name": "Switchboard-1 Telephone Speech Disfluency & Overlap Corpus",
        "hf_repo": "talkbank/switchboard",
        "official_url": "https://catalog.ldc.upenn.edu/LDC97S62",
        "target_use": "Mid-sentence self-repairs, filled pauses, and barge-in benchmarking",
    },
    "fisher": {
        "name": "Fisher English Training Speech (Part 1 & 2)",
        "hf_repo": "speechbrain/fisher_english",
        "official_url": "https://catalog.ldc.upenn.edu/LDC2004T19",
        "target_use": "Spontaneous turn overlaps and short backchannel acoustics",
    },
    "full_duplex_bench": {
        "name": "Full-Duplex-Bench (FDB) Turn-Taking Evaluation Suite",
        "hf_repo": "ntu-spml/Full-Duplex-Bench",
        "official_url": "https://huggingface.co/datasets/ntu-spml/Full-Duplex-Bench",
        "target_use": "Pause handling, backchanneling, and barge-in recovery evaluation",
    },
}


def fetch_manifests(output_dir: Path, pull_hf_hub: bool = False) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"datasets": {}}

    hf_api = None
    if pull_hf_hub:
        try:
            from huggingface_hub import HfApi  # type: ignore[import-not-found]

            hf_api = HfApi()
        except Exception:
            hf_api = None

    for key, info in DATASET_CATALOG.items():
        entry = dict(info)
        entry["hub_verified"] = False
        if hf_api is not None:
            try:
                ds_info = hf_api.dataset_info(info["hf_repo"])
                entry["hub_verified"] = True
                entry["sha"] = getattr(ds_info, "sha", None)
            except Exception as exc:
                entry["hub_error"] = str(exc)
        manifest["datasets"][key] = entry

    out_path = output_dir / "dataset_manifests.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch CANDOR/Switchboard/Fisher/FDB manifests")
    parser.add_argument("--output-dir", type=Path, default=Path("training/artifacts"))
    parser.add_argument("--pull-hf-hub", action="store_true", help="Query Hugging Face Hub API for repo metadata")
    args = parser.parse_args()
    out = fetch_manifests(args.output_dir, pull_hf_hub=args.pull_hf_hub)
    print(f"Saved dataset manifest to {out}")


if __name__ == "__main__":
    main()
