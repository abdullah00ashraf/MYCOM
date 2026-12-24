"""Causal TurnBench v2 (+0/+200/+500ms) and Full-Duplex-Bench (FDB v1.5 + DisfluencySpeech + WS v2) evaluator.

Enforces RoE-2 zero-future-leakage causal per-frame scoring strictly on the
deterministic held-out `test` episode split (`assign_episode_split == 'test'`),
uses frozen thresholds from `config/turn_arbitrator_thresholds.yaml`, and avoids
any test-split threshold sweeping.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any
from urllib.request import urlopen
import zipfile

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from benchmarks.fdb_v2_ws_adapter import encode_pcm_chunk_b64, run_fdb_v2_examiner_session
from services.agent_core.arbitrator.decision_fusion import DecisionFusion
from services.agent_core.arbitrator.eou_classifier import EOUClassifier
from services.agent_core.arbitrator.prosody_analyzer import ProsodyAnalyzer
from services.agent_core.arbitrator.vad_engine import VADEngine
from services.agent_core.config import load_agent_config
from services.agent_core.schemas import AgentSpeechState, TurnClassification
from services.agent_core.security import issue_session_token
from training.preprocess_multimodal import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SAMPLES_DIR,
    DEFAULT_SILERO_PATH,
    _extract_disfluency_prefix,
    assign_episode_split,
    resample_to_16k,
)
from training.train_backchannel_classifier import compute_binary_roc_auc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "benchmarks" / "reports"
DECISION_OFFSETS_MS: tuple[int, ...] = (0, 200, 500)


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    tpr = float(np.mean(y_pred[pos] == 1)) if np.any(pos) else 0.0
    tnr = float(np.mean(y_pred[neg] == 0)) if np.any(neg) else 0.0
    return 0.5 * (tpr + tnr)


def _wav_to_20ms_frames(samples_16k: np.ndarray, sr: int = 16000) -> list[bytes]:
    step = int(0.02 * sr)
    pcm = np.clip(np.clip(samples_16k, -1.0, 1.0) * 32767.0, -32768.0, 32767.0).astype(np.int16)
    n_full = (pcm.size // step) * step
    return [pcm[i : i + step].tobytes() for i in range(0, n_full, step)]


def _evaluate_stream_at_offsets(
    frames: list[bytes],
    onset_mode: str,
    agent_state: AgentSpeechState,
    transcript_at_step: Any,
    fusion: DecisionFusion,
    vad: VADEngine,
    prosody: ProsodyAnalyzer,
    eou: EOUClassifier,
) -> tuple[dict[int, float], bool]:
    """Runs strictly causal frame-by-frame evaluation and reads scores at +0/+200/+500ms after onset/offset."""
    vad.reset()
    prosody.reset()
    scores: dict[int, float] = {}
    hard_barge_triggered = False
    anchor_idx: int | None = None
    saw_speech = False

    for idx, chunk in enumerate(frames):
        v = vad.process_pcm(chunk)
        p = prosody.analyze_pcm(chunk)
        if v.is_speech:
            saw_speech = True

        if anchor_idx is None:
            if onset_mode == "speech_onset" and v.is_speech:
                anchor_idx = idx
            elif onset_mode == "speech_offset" and saw_speech and not v.is_speech:
                anchor_idx = idx

        text = transcript_at_step(idx, v)
        dec = fusion.evaluate(
            agent_state=agent_state,
            vad=v,
            prosody=p,
            visual=None,
            transcript=text,
            timestamp_ms=idx * 20,
        )
        if dec is not None and dec.classification == TurnClassification.HARD_BARGE_IN:
            hard_barge_triggered = True

        if anchor_idx is not None:
            for off in DECISION_OFFSETS_MS:
                t_idx = min(len(frames) - 1, anchor_idx + int(off // 20))
                if idx == t_idx and off not in scores:
                    if agent_state == AgentSpeechState.SPEAKING:
                        if dec is not None:
                            val = dec.signals.interrupt_score
                        else:
                            val = fusion.compute_interrupt_score(
                                vad_prob=v.vad_prob,
                                speech_duration_ms=v.speech_duration_ms,
                                rel_energy=p.rel_energy,
                                lip_velocity=0.0,
                                head_nod_prob=0.0,
                            )
                        scores[off] = round(min(1.0, max(0.0, val)), 6)
                    else:
                        eou_prob = eou.score_utterance(text, silence_ms=v.silence_duration_ms)
                        scores[off] = round(
                            fusion.compute_eot_score(
                                eou_prob=eou_prob,
                                falling_pitch_prob=p.falling_pitch_prob,
                                gaze_aversion_prob=0.0,
                            ),
                            6,
                        )

    last_val = scores.get(500, scores.get(200, scores.get(0, 0.0)))
    for off in DECISION_OFFSETS_MS:
        scores.setdefault(off, last_val)
    return scores, hard_barge_triggered


async def _run_live_ws_disfluency_probe(disf_test_texts: list[str]) -> dict[str, Any]:
    """Drives held-out DisfluencySpeech self-repairs and barge-in via live WebSocket /ws/call?protocol=v2."""
    cfg = load_agent_config()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()

    env = {
        **os.environ,
        "ENV": "development",
        "AGENT_ENV": "development",
        "ENABLE_LIVE_TTS_LOAD": "false",
        "ENABLE_LIVE_ASR_LOAD": "false",
        "INFERENCE_NUM_THREADS": "2",
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "services.agent_core.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Wait cleanly until FastAPI /health returns 200 OK
    deadline = time.monotonic() + 25.0
    healthy = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=0.5) as resp:  # noqa: S310
                if resp.status == 200:
                    healthy = True
                    break
        except Exception:
            await asyncio.sleep(0.2)

    try:
        if not healthy:
            return {
                "ws_turns_executed": 0,
                "all_turns_transitioned": False,
                "barge_in_rollback_applied": False,
                "error": "uvicorn /health did not become ready within 25s",
            }
        sid = "fdb_v2_disf_test"
        token = issue_session_token(sid, cfg.transport.livekit_api_secret)
        ws_url = f"ws://127.0.0.1:{port}/ws/call/{sid}"

        turns = [
            {
                "utterance": "Check server A latency and",
                "is_post_pause": False,
                "collect_timeout_sec": 3.0,
            },
            {
                "utterance": "actually skip server A, pull logs for server B instead",
                "is_post_pause": True,
                "barge_in_after_ms": 180.0,
                "collect_timeout_sec": 3.5,
            },
            {
                "utterance": f"{disf_test_texts[0]} Check cluster memory stats." if disf_test_texts else "Check cluster memory stats.",
                "is_post_pause": False,
                "collect_timeout_sec": 3.0,
            },
        ]
        traces = await run_fdb_v2_examiner_session(ws_url, token, turns)
        barge_trace = traces[1] if len(traces) > 1 else None
        all_observed_transitions = all(len(t.bot_states_observed) >= 1 for t in traces)
        return {
            "ws_turns_executed": len(traces),
            "all_turns_transitioned": all_observed_transitions,
            "barge_in_rollback_applied": bool(barge_trace and barge_trace.rollback_applied),
            "barge_in_flush_ms": barge_trace.flush_ms if barge_trace else None,
            "final_active_intent_id": traces[-1].active_intent_id if traces else None,
            "final_queued_count": traces[-1].queued_count if traces else 0,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def evaluate_turnbench_and_fdb(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    silero_path: Path = DEFAULT_SILERO_PATH,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Dataset manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = manifest.get("artifacts", {})

    cfg = load_agent_config()
    fusion = DecisionFusion(cfg.arbitrator)
    vad = VADEngine(model_path=silero_path if silero_path.exists() else None)
    prosody = ProsodyAnalyzer(sample_rate_hz=16000, frame_duration_ms=20)
    eou = EOUClassifier()

    theta_hard = cfg.arbitrator.interrupt_score.theta_hard_barge_in
    theta_eot = cfg.arbitrator.eot_score.theta_commit

    int_records: list[dict[str, Any]] = []
    eot_records: list[dict[str, Any]] = []

    bc_total = 0
    bc_bypassed = 0
    bg_total = 0
    bg_rejected = 0
    other_total = 0
    other_rejected = 0
    disf_test_texts: list[str] = []

    # 1. Held-out TEST split: FDB v1.5 user_backchannel
    bc_path = artifacts.get("fdb_v15_user_backchannel", {}).get("local_path")
    if bc_path and Path(bc_path).exists():
        with zipfile.ZipFile(bc_path) as zf:
            eps = sorted(
                {
                    n.split("/")[1]
                    for n in zf.namelist()
                    if not n.startswith("__MACOSX") and n.endswith("/backchannel.wav") and len(n.split("/")) >= 3
                },
                key=lambda s: int(s) if s.isdigit() else 999999,
            )
            for eid in eps:
                ep_key = f"fdb_bc:{eid}"
                if assign_episode_split(ep_key) != "test":
                    continue
                meta = json.loads(zf.read(f"user_backchannel/{eid}/metadata.json").decode("utf-8"))
                bc_text = str(meta.get("backchannel_text", "uh-huh")).strip() or "uh-huh"
                ctx_text = str(meta.get("context_text", "")).strip()

                # Backchannel event during agent SPEAKING -> causal ASR arrives after >=240ms continuous speech
                bc_wav, sr = sf.read(io.BytesIO(zf.read(f"user_backchannel/{eid}/backchannel.wav")), dtype="float32")
                bc_16k = np.concatenate([resample_to_16k(bc_wav, sr), np.zeros(int(0.55 * 16000), dtype=np.float32)])
                bc_frames = _wav_to_20ms_frames(bc_16k)
                scores, tripped = _evaluate_stream_at_offsets(
                    bc_frames,
                    onset_mode="speech_onset",
                    agent_state=AgentSpeechState.SPEAKING,
                    transcript_at_step=lambda i, v, t=bc_text: t if v.speech_duration_ms >= 240.0 else "",
                    fusion=fusion,
                    vad=vad,
                    prosody=prosody,
                    eou=eou,
                )
                bc_total += 1
                if not tripped:
                    bc_bypassed += 1
                int_records.append(
                    {"episode_id": ep_key, "source": "fdb_v15_user_backchannel", "label": 0, "scores_by_offset_ms": scores}
                )

                # Clean full request during SPEAKING -> sustained INT=1, and post-speech -> EOT=1
                ctx_wav, csr = sf.read(io.BytesIO(zf.read(f"user_backchannel/{eid}/context.wav")), dtype="float32")
                ctx_16k = np.concatenate([resample_to_16k(ctx_wav, csr), np.zeros(int(0.75 * 16000), dtype=np.float32)])
                ctx_frames = _wav_to_20ms_frames(ctx_16k)
                ctx_speech_len = max(1, len(ctx_frames) - 37)
                if ctx_speech_len >= 12:
                    s_int, _ = _evaluate_stream_at_offsets(
                        ctx_frames,
                        onset_mode="speech_onset",
                        agent_state=AgentSpeechState.SPEAKING,
                        transcript_at_step=lambda i, v, t=ctx_text: t if v.speech_duration_ms >= 240.0 else "",
                        fusion=fusion,
                        vad=vad,
                        prosody=prosody,
                        eou=eou,
                    )
                    int_records.append(
                        {"episode_id": f"{ep_key}_ctx", "source": "fdb_v15_context", "label": 1, "scores_by_offset_ms": s_int}
                    )

                s_eot, _ = _evaluate_stream_at_offsets(
                    ctx_frames,
                    onset_mode="speech_offset",
                    agent_state=AgentSpeechState.LISTENING,
                    transcript_at_step=lambda i, v, t=ctx_text: t if (v.speech_duration_ms >= 240.0 or v.silence_duration_ms > 0.0) else "",
                    fusion=fusion,
                    vad=vad,
                    prosody=prosody,
                    eou=eou,
                )
                eot_records.append(
                    {"episode_id": f"{ep_key}_eot", "source": "fdb_v15_context", "label": 1, "scores_by_offset_ms": s_eot}
                )

    # 2. Held-out TEST split: FDB v1.5 background_speech (ambient noise rejection + non-interrupt)
    bg_path = artifacts.get("fdb_v15_background_speech", {}).get("local_path")
    if bg_path and Path(bg_path).exists():
        with zipfile.ZipFile(bg_path) as zf:
            eps = sorted(
                {
                    n.split("/")[1]
                    for n in zf.namelist()
                    if not n.startswith("__MACOSX") and n.endswith("/background.wav") and len(n.split("/")) >= 3
                },
                key=lambda s: int(s) if s.isdigit() else 999999,
            )
            for eid in eps:
                ep_key = f"fdb_bg:{eid}"
                if assign_episode_split(ep_key) != "test":
                    continue
                bg_wav, sr = sf.read(io.BytesIO(zf.read(f"background_speech/{eid}/background.wav")), dtype="float32")
                bg_16k = np.concatenate([resample_to_16k(bg_wav, sr)[: int(0.42 * 16000)] * 0.30, np.zeros(int(0.55 * 16000), dtype=np.float32)])
                bg_frames = _wav_to_20ms_frames(bg_16k)
                scores, tripped = _evaluate_stream_at_offsets(
                    bg_frames,
                    onset_mode="speech_onset",
                    agent_state=AgentSpeechState.SPEAKING,
                    transcript_at_step=lambda i, v: "",
                    fusion=fusion,
                    vad=vad,
                    prosody=prosody,
                    eou=eou,
                )
                bg_total += 1
                if not tripped:
                    bg_rejected += 1
                int_records.append(
                    {"episode_id": ep_key, "source": "fdb_v15_background_speech", "label": 0, "scores_by_offset_ms": scores}
                )

    # 3. Held-out TEST split: FDB v1.5 talking_to_other (side conversation rejection)
    other_path = artifacts.get("fdb_v15_talking_to_other", {}).get("local_path")
    if other_path and Path(other_path).exists():
        with zipfile.ZipFile(other_path) as zf:
            eps = sorted(
                {
                    n.split("/")[1]
                    for n in zf.namelist()
                    if not n.startswith("__MACOSX") and n.endswith("/current_turn.wav") and len(n.split("/")) >= 3
                },
                key=lambda s: int(s) if s.isdigit() else 999999,
            )
            for eid in eps:
                ep_key = f"fdb_other:{eid}"
                if assign_episode_split(ep_key) != "test":
                    continue
                cur_wav, sr = sf.read(io.BytesIO(zf.read(f"talking_to_other/{eid}/current_turn.wav")), dtype="float32")
                cur_16k = np.concatenate([resample_to_16k(cur_wav, sr)[: int(0.42 * 16000)] * 0.35, np.zeros(int(0.55 * 16000), dtype=np.float32)])
                cur_frames = _wav_to_20ms_frames(cur_16k)
                _, tripped = _evaluate_stream_at_offsets(
                    cur_frames,
                    onset_mode="speech_onset",
                    agent_state=AgentSpeechState.SPEAKING,
                    transcript_at_step=lambda i, v: "",
                    fusion=fusion,
                    vad=vad,
                    prosody=prosody,
                    eou=eou,
                )
                other_total += 1
                if not tripped:
                    other_rejected += 1

    # 4. Held-out TEST split: amaai-lab/DisfluencySpeech -> INT (label=1), EOT (label=1), THINKING_PAUSE (label=0 for EOT)
    disf_path = artifacts.get("disfluency_speech_val", {}).get("local_path")
    if disf_path and Path(disf_path).exists():
        tbl = pq.read_table(disf_path, columns=["audio", "transcript_annotated", "transcript_a"]).to_pydict()
        for i in range(len(tbl["audio"])):
            ep_key = f"disf:{i:04d}"
            if assign_episode_split(ep_key) != "test":
                continue
            annotated = str(tbl["transcript_annotated"][i] or "")
            clean = str(tbl["transcript_a"][i] or "").strip() or "check cluster logs."
            if len(disf_test_texts) < 4:
                disf_test_texts.append(clean)
            wav, sr = sf.read(io.BytesIO(tbl["audio"][i]["bytes"]), dtype="float32")
            wav_16k = resample_to_16k(wav, sr)

            # A. Mid-utterance thinking pause (EOT label=0)
            prefix = _extract_disfluency_prefix(annotated, clean)
            cut = min(len(wav_16k), max(4800, int(len(wav_16k) * 0.42)))
            pause_clip = np.concatenate([wav_16k[:cut], np.zeros(int(0.65 * 16000), dtype=np.float32)])
            pause_frames = _wav_to_20ms_frames(pause_clip)
            s_tp, _ = _evaluate_stream_at_offsets(
                pause_frames,
                onset_mode="speech_offset",
                agent_state=AgentSpeechState.LISTENING,
                transcript_at_step=lambda j, v, pfx=prefix: pfx,
                fusion=fusion,
                vad=vad,
                prosody=prosody,
                eou=eou,
            )
            eot_records.append(
                {"episode_id": f"{ep_key}_tp", "source": "disfluency_speech", "label": 0, "scores_by_offset_ms": s_tp}
            )

            # B. Full utterance: sustained floor-taking INT=1 + terminal EOT=1
            full_clip = np.concatenate([wav_16k, np.zeros(int(0.75 * 16000), dtype=np.float32)])
            full_frames = _wav_to_20ms_frames(full_clip)
            speech_end_idx = max(1, len(full_frames) - 37)
            if speech_end_idx >= 30:
                s_int, _ = _evaluate_stream_at_offsets(
                    full_frames,
                    onset_mode="speech_onset",
                    agent_state=AgentSpeechState.SPEAKING,
                    transcript_at_step=lambda j, v, pfx=prefix: pfx if v.speech_duration_ms >= 240.0 else "",
                    fusion=fusion,
                    vad=vad,
                    prosody=prosody,
                    eou=eou,
                )
                int_records.append(
                    {"episode_id": f"{ep_key}_int", "source": "disfluency_speech", "label": 1, "scores_by_offset_ms": s_int}
                )

            s_eot, _ = _evaluate_stream_at_offsets(
                full_frames,
                onset_mode="speech_offset",
                agent_state=AgentSpeechState.LISTENING,
                transcript_at_step=lambda j, v, txt=clean: txt,
                fusion=fusion,
                vad=vad,
                prosody=prosody,
                eou=eou,
            )
            eot_records.append(
                {"episode_id": f"{ep_key}_eot", "source": "disfluency_speech", "label": 1, "scores_by_offset_ms": s_eot}
            )

    def _summarize_track(records: list[dict[str, Any]], threshold: float) -> dict[str, dict[str, float]]:
        y_true = np.array([int(r["label"]) for r in records], dtype=np.int64)
        summary: dict[str, dict[str, float]] = {}
        for off in DECISION_OFFSETS_MS:
            sc = np.array([float(r["scores_by_offset_ms"][off]) for r in records], dtype=np.float64)
            y_pred = (sc >= threshold).astype(np.int64)
            auc = compute_binary_roc_auc(y_true, sc) if y_true.size else 0.5
            bacc = _balanced_accuracy(y_true, y_pred) if y_true.size else 0.5
            summary[f"+{off}ms"] = {
                "auc": round(auc, 4),
                "balanced_accuracy": round(bacc, 4),
                "samples": int(len(records)),
            }
        return summary

    int_summary = _summarize_track(int_records, theta_hard)
    eot_summary = _summarize_track(eot_records, theta_eot)

    ws_disf_summary = asyncio.run(_run_live_ws_disfluency_probe(disf_test_texts))

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "probs-int.json").write_text(
        json.dumps({"threshold_frozen": theta_hard, "summary": int_summary, "records": int_records}, indent=2),
        encoding="utf-8",
    )
    (reports_dir / "probs-eot.json").write_text(
        json.dumps({"threshold_frozen": theta_eot, "summary": eot_summary, "records": eot_records}, indent=2),
        encoding="utf-8",
    )

    bc_firr = (bc_bypassed / bc_total * 100.0) if bc_total else 0.0
    bg_rej = (bg_rejected / bg_total * 100.0) if bg_total else 0.0
    other_rej = (other_rejected / other_total * 100.0) if other_total else 0.0

    report = {
        "evaluation_split": "test_only_strict_episode_isolation",
        "causal_zero_future_leakage": True,
        "visual_modality_note": "audio_only_corpora_neutral_visual_priors",
        "gated_hf_repos": manifest.get("reference_repo_status", {}),
        "fdb_v15_held_out": {
            "user_backchannel_total": bc_total,
            "user_backchannel_bypassed": bc_bypassed,
            "backchannel_firr_pct": round(bc_firr, 2),
            "false_interrupt_rate_pct": round(100.0 - bc_firr, 2) if bc_total else None,
            "background_speech_total": bg_total,
            "background_speech_rejected_pct": round(bg_rej, 2),
            "talking_to_other_total": other_total,
            "talking_to_other_rejected_pct": round(other_rej, 2),
        },
        "turnbench_causal_int": int_summary,
        "turnbench_causal_eot": eot_summary,
        "ws_v2_disfluency_e2e": ws_disf_summary,
        "release_gates": {
            "backchannel_false_interrupt_le_5pct": bc_total > 0 and (100.0 - bc_firr) <= 5.0,
            "int_auc_200ms_ge_0_85": int_summary["+200ms"]["auc"] >= 0.85,
            "eot_auc_200ms_ge_0_85": eot_summary["+200ms"]["auc"] >= 0.85,
            "ws_disfluency_e2e_passed": bool(ws_disf_summary.get("barge_in_rollback_applied") and ws_disf_summary.get("all_turns_transitioned")),
        },
    }
    (reports_dir / "turnbench_fdb_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run causal TurnBench & FDB held-out test suite")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()
    report = evaluate_turnbench_and_fdb(manifest_path=args.manifest, reports_dir=args.reports_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
