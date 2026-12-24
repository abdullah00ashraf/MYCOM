"""Extract causal multimodal frame features from cached FDB v1.5, DisfluencySpeech, and LibriSpeech audio.

All features match `DecisionFusion._blend_onnx_interrupt` 1-to-1 and use strict
deterministic episode-ID hashing (`70% train / 15% dev / 15% test`) with zero
future audio leakage. Audio-only corpora use neutral `0.0` visual priors
explicitly recorded in metadata (`visual_modality_note`).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly
import soundfile as sf

from services.agent_core.arbitrator.eou_classifier import EOUClassifier
from services.agent_core.arbitrator.prosody_analyzer import ProsodyAnalyzer
from services.agent_core.arbitrator.vad_engine import VADEngine

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "training" / "artifacts"
DEFAULT_MANIFEST_PATH = DEFAULT_ARTIFACTS_DIR / "dataset_manifests.json"
DEFAULT_SILERO_PATH = DEFAULT_ARTIFACTS_DIR / "silero_vad_v5.onnx"
DEFAULT_SAMPLES_DIR = PROJECT_ROOT / "benchmarks" / "samples"

FEATURE_NAMES: tuple[str, ...] = (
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
)

CLASS_NAMES: tuple[str, ...] = (
    "BACKCHANNEL",
    "THINKING_PAUSE",
    "HARD_BARGE_IN",
    "END_OF_TURN",
)


def assign_episode_split(episode_id: str) -> str:
    """Deterministically maps an episode ID to train (70%), dev (15%), or test (15%)."""
    bucket = int(hashlib.sha256(episode_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "dev"
    return "test"


def resample_to_16k(samples: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    if samples.ndim > 1:
        samples = np.mean(samples, axis=1)
    arr = samples.astype(np.float32)
    if orig_sr == target_sr or arr.size == 0:
        return arr
    from math import gcd

    g = gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    return resample_poly(arr, up, down).astype(np.float32)


def _float_to_pcm_chunks(samples_16k: np.ndarray, frame_ms: int = 20, sr: int = 16000) -> list[bytes]:
    step = int((frame_ms / 1000.0) * sr)
    clipped = np.clip(samples_16k, -1.0, 1.0)
    pcm_i16 = np.clip(clipped * 32767.0, -32768.0, 32767.0).astype(np.int16)
    n_full = (pcm_i16.size // step) * step
    if n_full <= 0:
        return []
    return [pcm_i16[i : i + step].tobytes() for i in range(0, n_full, step)]


def _build_feature_row(
    vad_prob: float,
    speech_duration_ms: float,
    rel_energy: float,
    pitch_hz: float,
    pitch_slope_hz_per_sec: float,
    energy_decay_ratio: float,
    eou_prob: float,
    silence_duration_ms: float,
) -> list[float]:
    return [
        float(np.clip(vad_prob, 0.0, 1.0)),
        float(min(1.0, max(0.0, speech_duration_ms) / 1000.0)),
        float(min(1.0, max(0.0, rel_energy) / 4.0)),
        float(max(0.0, pitch_hz) / 400.0),
        float(max(-1.0, min(1.0, pitch_slope_hz_per_sec / 100.0))),
        float(np.clip(energy_decay_ratio, 0.0, 1.0)),
        0.0,  # lip_aperture_ratio (audio-only corpus: neutral visual prior)
        0.0,  # lip_velocity
        0.0,  # gaze_averted
        0.0,  # head_nod_prob
        float(np.clip(eou_prob, 0.0, 1.0)),
        float(min(1.0, max(0.0, silence_duration_ms) / 1000.0)),
    ]


def _extract_disfluency_prefix(annotated: str, clean: str) -> str:
    """Builds a realistic incomplete mid-utterance prefix right at the first pause/repair marker."""
    match = re.search(r"\{[FDC]\b|\[", annotated)
    if match:
        raw_prefix = annotated[: match.start()].strip()
        cleaned = re.sub(r"[{}\[\]+]", "", raw_prefix).strip()
        words = cleaned.split()
        if words:
            return " ".join(words[: min(len(words), 6)])
    words = clean.split()
    half = max(1, min(5, len(words) // 2))
    return " ".join(words[:half]) + " and"


def _stream_frames(
    samples_16k: np.ndarray,
    vad: VADEngine,
    prosody: ProsodyAnalyzer,
    eou: EOUClassifier,
    transcript_fn: Any,
) -> list[tuple[list[float], Any, Any]]:
    vad.reset()
    prosody.reset()
    chunks = _float_to_pcm_chunks(samples_16k)
    total = max(1, len(chunks))
    out: list[tuple[list[float], Any, Any]] = []
    for idx, chunk in enumerate(chunks):
        v = vad.process_pcm(chunk)
        p = prosody.analyze_pcm(chunk)
        text = transcript_fn(idx, total, v)
        e = eou.score_utterance(text, silence_ms=v.silence_duration_ms)
        row = _build_feature_row(
            vad_prob=v.vad_prob,
            speech_duration_ms=v.speech_duration_ms,
            rel_energy=p.rel_energy,
            pitch_hz=p.pitch_hz,
            pitch_slope_hz_per_sec=p.pitch_slope_hz_per_sec,
            energy_decay_ratio=p.energy_decay_ratio,
            eou_prob=e,
            silence_duration_ms=v.silence_duration_ms,
        )
        out.append((row, v, p))
    return out


def build_real_multimodal_dataset(
    output: Path = DEFAULT_ARTIFACTS_DIR / "multimodal_features_real.npz",
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    silero_path: Path = DEFAULT_SILERO_PATH,
    max_samples_per_corpus: int = 120,
    seed: int = 42,
) -> dict[str, Any]:
    """Builds a real audio feature dataset strictly partitioned by episode ID."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Dataset manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = manifest.get("artifacts", {})

    vad = VADEngine(model_path=silero_path if silero_path.exists() else None)
    prosody = ProsodyAnalyzer(sample_rate_hz=16000, frame_duration_ms=20)
    eou = EOUClassifier()

    X_rows: list[list[float]] = []
    y_rows: list[int] = []
    split_rows: list[str] = []
    ep_rows: list[str] = []

    def _add(row: list[float], label: int, ep_id: str) -> None:
        X_rows.append(row)
        y_rows.append(label)
        split_rows.append(assign_episode_split(ep_id))
        ep_rows.append(ep_id)

    # 1. FDB v1.5 user_backchannel.zip -> real BACKCHANNEL (label 0) & HARD_BARGE_IN / END_OF_TURN from context
    bc_zip_path_str = artifacts.get("fdb_v15_user_backchannel", {}).get("local_path")
    if bc_zip_path_str and Path(bc_zip_path_str).exists():
        with zipfile.ZipFile(bc_zip_path_str) as zf:
            eps = sorted(
                {
                    n.split("/")[1]
                    for n in zf.namelist()
                    if not n.startswith("__MACOSX") and n.endswith("/backchannel.wav") and len(n.split("/")) >= 3
                },
                key=lambda s: int(s) if s.isdigit() else 999999,
            )[:max_samples_per_corpus]
            for eid in eps:
                ep_key = f"fdb_bc:{eid}"
                meta = json.loads(zf.read(f"user_backchannel/{eid}/metadata.json").decode("utf-8"))
                bc_text = str(meta.get("backchannel_text", "uh-huh")).strip() or "uh-huh"
                ctx_text = str(meta.get("context_text", "")).strip()

                bc_wav, sr = sf.read(io.BytesIO(zf.read(f"user_backchannel/{eid}/backchannel.wav")), dtype="float32")
                bc_16k = resample_to_16k(bc_wav, sr)
                frames = _stream_frames(
                    bc_16k,
                    vad,
                    prosody,
                    eou,
                    lambda idx, total, v, txt=bc_text: txt if idx >= 2 else "",
                )
                picked = 0
                for row, v, _p in frames:
                    if v.is_speech or v.vad_prob >= 0.45:
                        _add(row, 0, ep_key)
                        picked += 1
                        if picked >= 4:
                            break

                ctx_name = f"user_backchannel/{eid}/context.wav"
                if ctx_name in zf.namelist():
                    ctx_wav, csr = sf.read(io.BytesIO(zf.read(ctx_name)), dtype="float32")
                    ctx_16k = np.concatenate([resample_to_16k(ctx_wav, csr), np.zeros(int(0.70 * 16000), dtype=np.float32)])
                    ctx_frames = _stream_frames(
                        ctx_16k,
                        vad,
                        prosody,
                        eou,
                        lambda idx, total, v, txt=ctx_text: txt if idx > int(total * 0.45) else (txt.split()[0] if txt else ""),
                    )
                    barge_picked = 0
                    eot_picked = 0
                    for row, v, _p in ctx_frames:
                        if v.is_speech and v.speech_duration_ms >= 440.0 and barge_picked < 3:
                            _add(row, 2, ep_key)
                            barge_picked += 1
                        elif not v.is_speech and v.silence_duration_ms >= 320.0 and eot_picked < 2:
                            _add(row, 3, ep_key)
                            eot_picked += 1

    # 2. FDB v1.5 background_speech.zip -> ambient chatter (class 0 reject interrupt) + context (barge / EOT)
    bg_zip_path_str = artifacts.get("fdb_v15_background_speech", {}).get("local_path")
    if bg_zip_path_str and Path(bg_zip_path_str).exists():
        with zipfile.ZipFile(bg_zip_path_str) as zf:
            eps = sorted(
                {
                    n.split("/")[1]
                    for n in zf.namelist()
                    if not n.startswith("__MACOSX") and n.endswith("/background.wav") and len(n.split("/")) >= 3
                },
                key=lambda s: int(s) if s.isdigit() else 999999,
            )[:max_samples_per_corpus]
            for eid in eps:
                ep_key = f"fdb_bg:{eid}"
                meta = json.loads(zf.read(f"background_speech/{eid}/metadata.json").decode("utf-8"))
                ctx_text = str(meta.get("context_text", "")).strip()
                bg_wav, sr = sf.read(io.BytesIO(zf.read(f"background_speech/{eid}/background.wav")), dtype="float32")
                # Realistic ambient far-field bleed attenuation (-10 dB)
                bg_16k = resample_to_16k(bg_wav, sr) * 0.32
                frames = _stream_frames(
                    bg_16k[: int(0.36 * 16000)],
                    vad,
                    prosody,
                    eou,
                    lambda idx, total, v: "",
                )
                for row, v, _p in frames[-3:]:
                    _add(row, 0, ep_key)

                ctx_name = f"background_speech/{eid}/context.wav"
                if ctx_name in zf.namelist():
                    ctx_wav, csr = sf.read(io.BytesIO(zf.read(ctx_name)), dtype="float32")
                    ctx_16k = np.concatenate([resample_to_16k(ctx_wav, csr), np.zeros(int(0.60 * 16000), dtype=np.float32)])
                    ctx_frames = _stream_frames(
                        ctx_16k,
                        vad,
                        prosody,
                        eou,
                        lambda idx, total, v, txt=ctx_text: txt,
                    )
                    for row, v, _p in ctx_frames:
                        if not v.is_speech and 300.0 <= v.silence_duration_ms <= 560.0:
                            _add(row, 3, ep_key)
                            break

    # 3. FDB v1.5 talking_to_other.zip -> incomplete pauses / side talk
    other_zip_path_str = artifacts.get("fdb_v15_talking_to_other", {}).get("local_path")
    if other_zip_path_str and Path(other_zip_path_str).exists():
        with zipfile.ZipFile(other_zip_path_str) as zf:
            eps = sorted(
                {
                    n.split("/")[1]
                    for n in zf.namelist()
                    if not n.startswith("__MACOSX") and n.endswith("/context.wav") and len(n.split("/")) >= 3
                },
                key=lambda s: int(s) if s.isdigit() else 999999,
            )[:max_samples_per_corpus]
            for eid in eps:
                ep_key = f"fdb_other:{eid}"
                meta = json.loads(zf.read(f"talking_to_other/{eid}/metadata.json").decode("utf-8"))
                ctx_text = str(meta.get("context_text", "")).strip()
                ctx_wav, csr = sf.read(io.BytesIO(zf.read(f"talking_to_other/{eid}/context.wav")), dtype="float32")
                ctx_16k = resample_to_16k(ctx_wav, csr)
                # Cut mid-request with trailing pause -> THINKING_PAUSE + sustained segment -> HARD_BARGE_IN
                half_idx = max(3200, int(len(ctx_16k) * 0.55))
                mid_pause_wav = np.concatenate([ctx_16k[:half_idx], np.zeros(int(0.50 * 16000), dtype=np.float32)])
                words = ctx_text.split()
                partial = (" ".join(words[: max(1, len(words) // 2)]) + " and").strip()
                frames = _stream_frames(
                    mid_pause_wav,
                    vad,
                    prosody,
                    eou,
                    lambda idx, total, v, txt=partial: txt,
                )
                for row, v, _p in frames:
                    if not v.is_speech and 240.0 <= v.silence_duration_ms <= 460.0:
                        _add(row, 1, ep_key)
                        break

    # 4. amaai-lab/DisfluencySpeech validation parquet (250 real English spontaneous recordings)
    disf_path_str = artifacts.get("disfluency_speech_val", {}).get("local_path")
    if disf_path_str and Path(disf_path_str).exists():
        tbl = pq.read_table(disf_path_str, columns=["audio", "transcript_annotated", "transcript_a"])
        rows = tbl.to_pydict()
        n_disf = min(len(rows["audio"]), max_samples_per_corpus)
        for i in range(n_disf):
            ep_key = f"disf:{i:04d}"
            audio_obj = rows["audio"][i]
            annotated = str(rows["transcript_annotated"][i] or "")
            clean = str(rows["transcript_a"][i] or "").strip() or "check system status."
            wav, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32")
            wav_16k = resample_to_16k(wav, sr)

            # A. Mid-utterance filled-pause / repair THINKING_PAUSE (class 1)
            prefix = _extract_disfluency_prefix(annotated, clean)
            cut = min(len(wav_16k), max(4800, int(len(wav_16k) * 0.42)))
            pause_clip = np.concatenate([wav_16k[:cut], np.zeros(int(0.55 * 16000), dtype=np.float32)])
            tp_frames = _stream_frames(
                pause_clip,
                vad,
                prosody,
                eou,
                lambda idx, total, v, pfx=prefix: pfx,
            )
            tp_picked = 0
            for row, v, _p in tp_frames:
                if not v.is_speech and 220.0 <= v.silence_duration_ms <= 500.0:
                    _add(row, 1, ep_key)
                    tp_picked += 1
                    if tp_picked >= 2:
                        break

            # B. Full utterance -> sustained floor-taking speech (class 2) & terminal END_OF_TURN (class 3)
            full_clip = np.concatenate([wav_16k, np.zeros(int(0.70 * 16000), dtype=np.float32)])
            full_frames = _stream_frames(
                full_clip,
                vad,
                prosody,
                eou,
                lambda idx, total, v, pfx=prefix, full=clean: full if idx > int(total * 0.65) else pfx,
            )
            barge_picked = 0
            eot_picked = 0
            for row, v, _p in full_frames:
                if v.is_speech and v.speech_duration_ms >= 460.0 and barge_picked < 3:
                    _add(row, 2, ep_key)
                    barge_picked += 1
                elif not v.is_speech and 300.0 <= v.silence_duration_ms <= 660.0 and eot_picked < 2:
                    _add(row, 3, ep_key)
                    eot_picked += 1

    # 5. Local real LibriSpeech recordings for additional floor-taking / terminal coverage
    for wav_path in sorted(DEFAULT_SAMPLES_DIR.glob("librispeech_*.wav")):
        ep_key = f"libri:{wav_path.stem}"
        wav, sr = sf.read(str(wav_path), dtype="float32")
        wav_16k = np.concatenate([resample_to_16k(wav, sr), np.zeros(int(0.65 * 16000), dtype="float32")])
        frames = _stream_frames(
            wav_16k,
            vad,
            prosody,
            eou,
            lambda idx, total, v: "Check the logs for production cluster." if idx > int(total * 0.70) else "wait stop checking now",
        )
        b_cnt = 0
        e_cnt = 0
        for row, v, _p in frames:
            if v.is_speech and v.speech_duration_ms >= 480.0 and b_cnt < 4:
                _add(row, 2, ep_key)
                b_cnt += 1
            elif not v.is_speech and v.silence_duration_ms >= 320.0 and e_cnt < 2:
                _add(row, 3, ep_key)
                e_cnt += 1

    X = np.asarray(X_rows, dtype=np.float32)
    y = np.asarray(y_rows, dtype=np.int64)
    splits_arr = np.asarray(split_rows)
    eps_arr = np.asarray(ep_rows)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    X = X[perm]
    y = y[perm]
    splits_arr = splits_arr[perm]
    eps_arr = eps_arr[perm]

    split_counts = {s: int(np.sum(splits_arr == s)) for s in ("train", "dev", "test")}
    class_counts = {CLASS_NAMES[i]: int(np.sum(y == i)) for i in range(len(CLASS_NAMES))}
    metadata = {
        "visual_modality_note": "audio_only_corpora_neutral_visual_priors_0.0",
        "split_strategy": "deterministic_sha256_episode_isolation_70_15_15",
        "split_counts": split_counts,
        "class_counts": class_counts,
        "unique_episodes": int(len(set(ep_rows))),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        X=X,
        y=y,
        splits=splits_arr,
        episode_ids=eps_arr,
        feature_names=np.asarray(FEATURE_NAMES),
        class_names=np.asarray(CLASS_NAMES),
        metadata_json=np.asarray([json.dumps(metadata)]),
    )
    return {
        "output": str(output),
        "total_samples": int(len(X)),
        **metadata,
    }


def build_synthetic_multimodal_dataset(
    num_samples: int = 4000,
    seed: int = 42,
    output: Path = DEFAULT_ARTIFACTS_DIR / "multimodal_features.npz",
) -> Path:
    """Legacy deterministic synthetic dataset builder kept for unit-test backward compatibility."""
    rng = np.random.default_rng(seed)
    per_class = num_samples // 4
    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []

    for cls_idx in range(4):
        if cls_idx == 0:  # BACKCHANNEL
            feats = np.column_stack([
                rng.uniform(0.55, 0.92, per_class),
                rng.uniform(0.08, 0.30, per_class),
                rng.uniform(0.20, 0.50, per_class),
                rng.uniform(0.35, 0.60, per_class),
                rng.uniform(-0.15, 0.15, per_class),
                rng.uniform(0.10, 0.45, per_class),
                rng.uniform(0.05, 0.25, per_class),
                rng.uniform(0.05, 0.30, per_class),
                rng.binomial(1, 0.08, per_class),
                rng.uniform(0.55, 0.98, per_class),
                rng.uniform(0.30, 0.70, per_class),
                rng.uniform(0.00, 0.15, per_class),
            ])
        elif cls_idx == 1:  # THINKING_PAUSE
            feats = np.column_stack([
                rng.uniform(0.02, 0.22, per_class),
                rng.uniform(0.00, 0.15, per_class),
                rng.uniform(0.05, 0.35, per_class),
                rng.uniform(0.35, 0.55, per_class),
                rng.uniform(-0.15, 0.25, per_class),
                rng.uniform(0.15, 0.40, per_class),
                rng.uniform(0.01, 0.12, per_class),
                rng.uniform(0.00, 0.15, per_class),
                rng.binomial(1, 0.85, per_class),
                rng.uniform(0.00, 0.20, per_class),
                rng.uniform(0.05, 0.38, per_class),
                rng.uniform(0.25, 0.90, per_class),
            ])
        elif cls_idx == 2:  # HARD_BARGE_IN
            feats = np.column_stack([
                rng.uniform(0.80, 0.99, per_class),
                rng.uniform(0.45, 1.00, per_class),
                rng.uniform(0.60, 1.00, per_class),
                rng.uniform(0.42, 0.85, per_class),
                rng.uniform(-0.10, 0.55, per_class),
                rng.uniform(0.00, 0.20, per_class),
                rng.uniform(0.35, 0.85, per_class),
                rng.uniform(0.45, 0.98, per_class),
                rng.binomial(1, 0.10, per_class),
                rng.uniform(0.00, 0.15, per_class),
                rng.uniform(0.25, 0.85, per_class),
                rng.uniform(0.00, 0.05, per_class),
            ])
        else:  # END_OF_TURN
            feats = np.column_stack([
                rng.uniform(0.01, 0.18, per_class),
                rng.uniform(0.00, 0.10, per_class),
                rng.uniform(0.02, 0.25, per_class),
                rng.uniform(0.25, 0.42, per_class),
                rng.uniform(-0.95, -0.35, per_class),
                rng.uniform(0.65, 1.00, per_class),
                rng.uniform(0.00, 0.08, per_class),
                rng.uniform(0.00, 0.10, per_class),
                rng.binomial(1, 0.12, per_class),
                rng.uniform(0.00, 0.25, per_class),
                rng.uniform(0.75, 0.99, per_class),
                rng.uniform(0.30, 0.95, per_class),
            ])
        X_parts.append(feats.astype(np.float32))
        y_parts.append(np.full(per_class, cls_idx, dtype=np.int64))

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        X=X,
        y=y,
        feature_names=np.asarray(FEATURE_NAMES),
        class_names=np.asarray(CLASS_NAMES),
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess multimodal turn-arbitrator features")
    parser.add_argument("--num-samples", type=int, default=4000)
    parser.add_argument("--output", type=Path, default=DEFAULT_ARTIFACTS_DIR / "multimodal_features_real.npz")
    parser.add_argument("--real", action="store_true", help="Extract real acoustic features from HF FDB/Disfluency cache")
    parser.add_argument("--max-per-corpus", type=int, default=120)
    args = parser.parse_args()

    if args.real or args.output.name.endswith("_real.npz"):
        summary = build_real_multimodal_dataset(output=args.output, max_samples_per_corpus=args.max_per_corpus)
        print(f"Real multimodal dataset summary: {json.dumps(summary)}")
    else:
        out_path = build_synthetic_multimodal_dataset(num_samples=args.num_samples, output=args.output)
        print(f"Dataset saved cleanly to {out_path}")


if __name__ == "__main__":
    main()
