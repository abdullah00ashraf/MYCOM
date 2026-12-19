"""Multimodal alignment preprocessing: acoustic prosody + facial landmarks + EOU features."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


FEATURE_NAMES = [
    "vad_prob",
    "speech_duration_norm",
    "rel_energy_norm",
    "pitch_hz_norm",
    "pitch_slope_norm",
    "energy_decay_ratio",
    "lip_aperture_ratio",
    "lip_velocity",
    "gaze_averted",
    "head_nod_prob",
    "eou_prob",
    "silence_duration_norm",
]

CLASS_NAMES = [
    "BACKCHANNEL",
    "THINKING_PAUSE",
    "HARD_BARGE_IN",
    "END_OF_TURN",
]


def build_multimodal_dataset(
    num_samples: int = 4000,
    seed: int = 42,
    output_path: Path = Path("training/artifacts/multimodal_features.npz"),
) -> Path:
    """Aligns 12-dim multimodal vectors from acoustic/visual turn-taking priors.

    Class mapping:
      0 -> BACKCHANNEL     (short duration, flat/affirmative pitch, moderate energy, frequent head nod)
      1 -> THINKING_PAUSE  (low VAD now, brief silence, low EOU, averted gaze, steady pitch)
      2 -> HARD_BARGE_IN   (high VAD, longer speech > 380ms, high energy & lip velocity, low nod)
      3 -> END_OF_TURN     (silence >= 250ms, high EOU, falling terminal pitch, engaged gaze)
    """
    rng = np.random.default_rng(seed)
    per_class = num_samples // 4
    features_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    # 0: BACKCHANNEL
    x0 = np.column_stack([
        rng.uniform(0.65, 0.96, per_class),       # vad_prob
        rng.uniform(0.10, 0.34, per_class),       # speech_duration_norm (100-340ms)
        rng.uniform(0.25, 0.58, per_class),       # rel_energy_norm
        rng.uniform(0.32, 0.58, per_class),       # pitch_hz_norm
        rng.normal(0.0, 0.12, per_class),         # pitch_slope_norm (flat)
        rng.uniform(0.10, 0.40, per_class),       # energy_decay_ratio
        rng.uniform(0.15, 0.40, per_class),       # lip_aperture_ratio
        rng.uniform(0.10, 0.38, per_class),       # lip_velocity
        rng.binomial(1, 0.15, per_class),         # gaze_averted
        rng.uniform(0.55, 0.95, per_class),       # head_nod_prob
        rng.uniform(0.10, 0.35, per_class),       # eou_prob
        rng.uniform(0.00, 0.08, per_class),       # silence_duration_norm
    ])
    features_list.append(x0)
    labels_list.append(np.zeros(per_class, dtype=np.int64))

    # 1: THINKING_PAUSE
    x1 = np.column_stack([
        rng.uniform(0.02, 0.25, per_class),
        rng.uniform(0.00, 0.06, per_class),
        rng.uniform(0.05, 0.20, per_class),
        rng.uniform(0.30, 0.55, per_class),
        rng.normal(0.05, 0.15, per_class),
        rng.uniform(0.05, 0.35, per_class),
        rng.uniform(0.05, 0.25, per_class),
        rng.uniform(0.02, 0.20, per_class),
        rng.binomial(1, 0.78, per_class),
        rng.uniform(0.00, 0.25, per_class),
        rng.uniform(0.08, 0.36, per_class),
        rng.uniform(0.26, 0.60, per_class),
    ])
    features_list.append(x1)
    labels_list.append(np.ones(per_class, dtype=np.int64))

    # 2: HARD_BARGE_IN
    x2 = np.column_stack([
        rng.uniform(0.80, 0.99, per_class),
        rng.uniform(0.42, 0.98, per_class),
        rng.uniform(0.58, 1.00, per_class),
        rng.uniform(0.35, 0.75, per_class),
        rng.normal(0.15, 0.22, per_class),
        rng.uniform(0.05, 0.30, per_class),
        rng.uniform(0.35, 0.85, per_class),
        rng.uniform(0.52, 0.98, per_class),
        rng.binomial(1, 0.10, per_class),
        rng.uniform(0.00, 0.20, per_class),
        rng.uniform(0.15, 0.55, per_class),
        rng.uniform(0.00, 0.05, per_class),
    ])
    features_list.append(x2)
    labels_list.append(np.full(per_class, 2, dtype=np.int64))

    # 3: END_OF_TURN
    x3 = np.column_stack([
        rng.uniform(0.01, 0.20, per_class),
        rng.uniform(0.00, 0.05, per_class),
        rng.uniform(0.02, 0.18, per_class),
        rng.uniform(0.25, 0.48, per_class),
        rng.uniform(-0.85, -0.30, per_class),
        rng.uniform(0.55, 0.95, per_class),
        rng.uniform(0.02, 0.16, per_class),
        rng.uniform(0.00, 0.14, per_class),
        rng.binomial(1, 0.12, per_class),
        rng.uniform(0.05, 0.35, per_class),
        rng.uniform(0.72, 0.98, per_class),
        rng.uniform(0.28, 0.95, per_class),
    ])
    features_list.append(x3)
    labels_list.append(np.full(per_class, 3, dtype=np.int64))

    X = np.vstack(features_list).astype(np.float32)
    y = np.concatenate(labels_list).astype(np.int64)
    perm = rng.permutation(X.shape[0])
    X = X[perm]
    y = y[perm]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, X=X, y=y, feature_names=np.array(FEATURE_NAMES), class_names=np.array(CLASS_NAMES))
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess multimodal turn-arbitrator features")
    parser.add_argument("--num-samples", type=int, default=4000)
    parser.add_argument("--output", type=Path, default=Path("training/artifacts/multimodal_features.npz"))
    args = parser.parse_args()
    out = build_multimodal_dataset(num_samples=args.num_samples, output_path=args.output)
    print(f"Saved multimodal dataset to {out}")


if __name__ == "__main__":
    main()
