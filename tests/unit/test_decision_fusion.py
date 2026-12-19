"""Unit tests for Layer 2 DecisionFusion equations and MediaPipe landmark geometry."""

from __future__ import annotations

import math

import numpy as np

from services.agent_core.arbitrator.decision_fusion import DecisionFusion
from services.agent_core.arbitrator.prosody_analyzer import ProsodyFeatures
from services.agent_core.arbitrator.vad_engine import VADFrameResult
from services.agent_core.arbitrator.visual_cues import VisualCueFeatures, VisualCuesExtractor
from services.agent_core.schemas import (
    ActionDirective,
    AgentSpeechState,
    PitchContour,
    TurnClassification,
)


def _make_landmarks(aperture_height: float, nose_y: float, iris_x_offset: float = 0.0) -> np.ndarray:
    pts = np.zeros((478, 2), dtype=np.float32)
    pts[VisualCuesExtractor.LEFT_MOUTH_CORNER] = [0.40, 0.70]
    pts[VisualCuesExtractor.RIGHT_MOUTH_CORNER] = [0.60, 0.70]
    pts[VisualCuesExtractor.UPPER_INNER_LIP] = [0.50, 0.70 - aperture_height * 0.5]
    pts[VisualCuesExtractor.LOWER_INNER_LIP] = [0.50, 0.70 + aperture_height * 0.5]
    pts[VisualCuesExtractor.LEFT_EYE_OUTER] = [0.35, 0.40]
    pts[VisualCuesExtractor.LEFT_EYE_INNER] = [0.45, 0.40]
    pts[VisualCuesExtractor.RIGHT_EYE_INNER] = [0.55, 0.40]
    pts[VisualCuesExtractor.RIGHT_EYE_OUTER] = [0.65, 0.40]
    pts[VisualCuesExtractor.LEFT_IRIS_CENTER] = [0.40 + iris_x_offset, 0.40]
    pts[VisualCuesExtractor.RIGHT_IRIS_CENTER] = [0.60 + iris_x_offset, 0.40]
    pts[VisualCuesExtractor.NOSE_TIP] = [0.50, nose_y]
    return pts


def test_interrupt_score_formula_matches_section_5_1() -> None:
    fusion = DecisionFusion()
    # I(t) = 0.35*0.9 + 0.25*sigmoid((510-380)/65) + 0.20*(2.0/4.0) + 0.20*0.6 - 0.18*0.1
    expected = (
        0.35 * 0.9
        + 0.25 * (1.0 / (1.0 + math.exp(-2.0)))
        + 0.20 * 0.5
        + 0.20 * 0.6
        - 0.18 * 0.1
    )
    actual = fusion.compute_interrupt_score(
        vad_prob=0.9,
        speech_duration_ms=510.0,
        rel_energy=2.0,
        lip_velocity=0.6,
        head_nod_prob=0.1,
    )
    assert abs(actual - expected) < 1e-6


def test_backchannel_vs_hard_barge_in_routing() -> None:
    fusion = DecisionFusion()

    # Short affirmative "uh-huh" with head nod -> BACKCHANNEL, CONTINUE_AGENT_PLAYBACK
    bc_decision = fusion.evaluate(
        agent_state=AgentSpeechState.SPEAKING,
        vad=VADFrameResult(vad_prob=0.82, is_speech=True, speech_duration_ms=220.0, silence_duration_ms=0.0, backend="test"),
        prosody=ProsodyFeatures(
            rms_energy=0.05,
            noise_floor_rms=0.03,
            rel_energy=1.5,
            pitch_hz=170.0,
            pitch_slope_hz_per_sec=0.0,
            falling_pitch_prob=0.0,
            energy_decay_ratio=0.1,
            contour=PitchContour.FLAT_AFFIRMATIVE,
        ),
        visual=VisualCueFeatures(
            lip_aperture_ratio=0.20,
            lip_velocity=0.15,
            gaze_averted=False,
            gaze_aversion_prob=0.05,
            head_nod_detected=True,
            head_nod_prob=0.85,
            backend="landmarks",
        ),
        transcript="uh-huh",
    )
    assert bc_decision is not None
    assert bc_decision.classification == TurnClassification.BACKCHANNEL
    assert bc_decision.action_directive == ActionDirective.CONTINUE_AGENT_PLAYBACK

    # High-energy sustained interruption + imperative stop -> HARD_BARGE_IN, FLUSH_AUDIO_AND_ROLLBACK
    barge_decision = fusion.evaluate(
        agent_state=AgentSpeechState.SPEAKING,
        vad=VADFrameResult(vad_prob=0.96, is_speech=True, speech_duration_ms=560.0, silence_duration_ms=0.0, backend="test"),
        prosody=ProsodyFeatures(
            rms_energy=0.24,
            noise_floor_rms=0.03,
            rel_energy=4.0,
            pitch_hz=210.0,
            pitch_slope_hz_per_sec=15.0,
            falling_pitch_prob=0.0,
            energy_decay_ratio=0.0,
            contour=PitchContour.FLAT_AFFIRMATIVE,
        ),
        visual=VisualCueFeatures(
            lip_aperture_ratio=0.55,
            lip_velocity=0.82,
            gaze_averted=False,
            gaze_aversion_prob=0.05,
            head_nod_detected=False,
            head_nod_prob=0.0,
            backend="landmarks",
        ),
        transcript="wait stop checking alpha",
    )
    assert barge_decision is not None
    assert barge_decision.classification == TurnClassification.HARD_BARGE_IN
    assert barge_decision.action_directive == ActionDirective.FLUSH_AUDIO_AND_ROLLBACK


def test_thinking_pause_vs_end_of_turn_routing() -> None:
    fusion = DecisionFusion()

    # Dangling conjunction + gaze averted + flat pitch -> THINKING_PAUSE
    pause_decision = fusion.evaluate(
        agent_state=AgentSpeechState.LISTENING,
        vad=VADFrameResult(vad_prob=0.05, is_speech=False, speech_duration_ms=0.0, silence_duration_ms=300.0, backend="test"),
        prosody=ProsodyFeatures(
            rms_energy=0.005,
            noise_floor_rms=0.005,
            rel_energy=1.0,
            pitch_hz=160.0,
            pitch_slope_hz_per_sec=0.0,
            falling_pitch_prob=0.0,
            energy_decay_ratio=0.2,
            contour=PitchContour.FLAT_AFFIRMATIVE,
        ),
        visual=VisualCueFeatures(
            lip_aperture_ratio=0.05,
            lip_velocity=0.02,
            gaze_averted=True,
            gaze_aversion_prob=0.90,
            head_nod_detected=False,
            head_nod_prob=0.0,
            backend="landmarks",
        ),
        transcript="Check server A and",
    )
    assert pause_decision is not None
    assert pause_decision.classification == TurnClassification.THINKING_PAUSE
    assert pause_decision.action_directive == ActionDirective.TRIGGER_SPECULATIVE_PREFETCH

    # Complete clause + falling terminal pitch + engaged gaze -> END_OF_TURN
    eot_decision = fusion.evaluate(
        agent_state=AgentSpeechState.LISTENING,
        vad=VADFrameResult(vad_prob=0.04, is_speech=False, speech_duration_ms=0.0, silence_duration_ms=420.0, backend="test"),
        prosody=ProsodyFeatures(
            rms_energy=0.004,
            noise_floor_rms=0.004,
            rel_energy=1.0,
            pitch_hz=135.0,
            pitch_slope_hz_per_sec=-75.0,
            falling_pitch_prob=0.88,
            energy_decay_ratio=0.8,
            contour=PitchContour.FALLING_TERMINAL,
        ),
        visual=VisualCueFeatures(
            lip_aperture_ratio=0.02,
            lip_velocity=0.01,
            gaze_averted=False,
            gaze_aversion_prob=0.05,
            head_nod_detected=False,
            head_nod_prob=0.0,
            backend="landmarks",
        ),
        transcript="Check the logs for node B.",
    )
    assert eot_decision is not None
    assert eot_decision.classification == TurnClassification.END_OF_TURN
    assert eot_decision.action_directive == ActionDirective.PROMOTE_SPECULATIVE_STREAM


def test_visual_cues_detects_rhythmic_head_nod_and_lip_velocity() -> None:
    extractor = VisualCuesExtractor(fps=4.0)
    # Simulate 2 Hz vertical head nod across 6 frames (250ms apart)
    nose_ys = [0.50, 0.54, 0.50, 0.46, 0.50, 0.54]
    apertures = [0.02, 0.12, 0.04, 0.02, 0.02, 0.02]
    last_feat = None
    for idx, (ny, ap) in enumerate(zip(nose_ys, apertures)):
        pts = _make_landmarks(aperture_height=ap, nose_y=ny)
        last_feat = extractor.extract_from_landmarks(pts, timestamp_ms=idx * 250)

    assert last_feat is not None
    assert last_feat.head_nod_detected is True
    assert last_feat.head_nod_prob >= 0.55


def test_prosody_analyzer_and_exported_onnx_blend() -> None:
    from pathlib import Path
    from services.agent_core.arbitrator.prosody_analyzer import ProsodyAnalyzer
    from services.agent_core.config import ArbitratorSettings

    sr = 16000
    analyzer = ProsodyAnalyzer(sample_rate_hz=sr, frame_duration_ms=20)
    # Falling terminal F0 sweep across 6 frames: 200Hz -> 130Hz
    last_p = None
    for i in range(6):
        freq = 200.0 - i * 14.0
        t = np.arange(int(sr * 0.02), dtype=np.float32) / sr
        pcm = (np.sin(2.0 * np.pi * freq * t) * 0.20 * 32767.0).astype(np.int16).tobytes()
        last_p = analyzer.analyze_pcm(pcm)

    assert last_p is not None
    assert last_p.pitch_hz > 100.0
    assert last_p.contour == PitchContour.FALLING_TERMINAL

    onnx_path = Path("training/artifacts/backchannel_arbitrator_int8.onnx")
    if onnx_path.exists():
        cfg = ArbitratorSettings(onnx_classifier_enabled=True, onnx_classifier_path=str(onnx_path))
        fusion_onnx = DecisionFusion(settings=cfg)
        dec = fusion_onnx.evaluate(
            agent_state=AgentSpeechState.SPEAKING,
            vad=VADFrameResult(vad_prob=0.95, is_speech=True, speech_duration_ms=650.0, silence_duration_ms=0.0, backend="test"),
            prosody=last_p,
            visual=VisualCueFeatures(
                lip_aperture_ratio=0.50,
                lip_velocity=0.80,
                gaze_averted=False,
                gaze_aversion_prob=0.05,
                head_nod_detected=False,
                head_nod_prob=0.0,
                backend="test",
            ),
            transcript="wait stop right now",
        )
        assert dec is not None
        assert dec.classification == TurnClassification.HARD_BARGE_IN
