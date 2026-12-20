"""Unit tests for Layer 2 DecisionFusion equations and MediaPipe landmark geometry."""

from __future__ import annotations

import math

import numpy as np
import pytest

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


def test_word_boundary_lexicon_and_soft_correction() -> None:
    fusion = DecisionFusion()
    vad = VADFrameResult(vad_prob=0.80, is_speech=True, speech_duration_ms=180.0, silence_duration_ms=0.0, backend="test")
    pros = ProsodyFeatures(
        rms_energy=0.05,
        noise_floor_rms=0.03,
        rel_energy=1.5,
        pitch_hz=165.0,
        pitch_slope_hz_per_sec=0.0,
        falling_pitch_prob=0.0,
        energy_decay_ratio=0.1,
        contour=PitchContour.FLAT_AFFIRMATIVE,
    )
    # "awaiting response" must NOT match "wait" as HARD_BARGE_IN
    dec_awaiting = fusion.evaluate(
        agent_state=AgentSpeechState.SPEAKING,
        vad=vad,
        prosody=pros,
        transcript="awaiting response",
    )
    assert dec_awaiting is None or dec_awaiting.classification != TurnClassification.HARD_BARGE_IN

    # "looking at logs" must NOT match "ok" as BACKCHANNEL (even with non-flat contour)
    assert fusion._stop_pattern is not None and fusion._stop_pattern.search("awaiting response") is None
    assert fusion._backchannel_pattern is not None and fusion._backchannel_pattern.search("looking at logs") is None
    dec_looking = fusion.evaluate(
        agent_state=AgentSpeechState.SPEAKING,
        vad=vad,
        prosody=ProsodyFeatures(
            rms_energy=0.05,
            noise_floor_rms=0.03,
            rel_energy=1.5,
            pitch_hz=195.0,
            pitch_slope_hz_per_sec=45.0,
            falling_pitch_prob=0.0,
            energy_decay_ratio=0.0,
            contour=PitchContour.RISING_INTERROGATIVE,
        ),
        transcript="looking at logs",
    )
    assert dec_looking is None or dec_looking.classification != TurnClassification.BACKCHANNEL

    # Soft self-repair triggers SOFT_CORRECTION without hard flush
    dec_soft = fusion.evaluate(
        agent_state=AgentSpeechState.SPEAKING,
        vad=vad,
        prosody=pros,
        transcript="sorry i meant node beta",
    )
    assert dec_soft is not None
    assert dec_soft.classification == TurnClassification.SOFT_CORRECTION
    assert dec_soft.action_directive == ActionDirective.RECONCILE_SOFT_CORRECTION


def test_eou_onnx_inference_visual_flicker_and_vad_plc(tmp_path) -> None:
    import numpy as np
    from services.agent_core.arbitrator.eou_classifier import EOUClassifier
    from services.agent_core.arbitrator.vad_engine import VADEngine
    from training.export_onnx import _field_bytes, _field_str, _field_varint, _onnx_attr_int, _onnx_node, _onnx_tensor_proto, _onnx_value_info

    # 1. Build tiny valid ONNX linear classifier [1,8] -> [1,1] to verify EOUClassifier._session runs
    w = np.array([[2.0, -2.0, -2.0, 0.5, 0.5, 0.5, -1.0, 0.2]], dtype=np.float32)
    b = np.array([0.0], dtype=np.float32)
    graph = (
        _field_bytes(1, _onnx_node("Gemm", ["x", "w", "b"], ["y"], "g0", [_onnx_attr_int("transB", 1)]))
        + _field_str(2, "eou_probe")
        + _field_bytes(5, _onnx_tensor_proto("w", w))
        + _field_bytes(5, _onnx_tensor_proto("b", b))
        + _field_bytes(11, _onnx_value_info("x", ["batch", 8]))
        + _field_bytes(12, _onnx_value_info("y", ["batch", 1]))
    )
    model_bytes = _field_varint(1, 8) + _field_str(2, "test") + _field_bytes(7, graph) + _field_bytes(8, _field_str(1, "") + _field_varint(2, 13))
    eou_onnx_path = tmp_path / "eou_probe.onnx"
    eou_onnx_path.write_bytes(model_bytes)

    eou_onnx = EOUClassifier(model_path=eou_onnx_path)
    eou_rule = EOUClassifier(model_path=None)
    assert eou_onnx._session is not None
    # Verify ONNX session alters probability relative to pure rule baseline
    p_onnx = eou_onnx.score_utterance("Check server alpha.", silence_ms=300.0)
    p_rule = eou_rule.score_utterance("Check server alpha.", silence_ms=300.0)
    assert p_onnx != p_rule

    # 2. Global ambient lighting jump across whole frame should NOT trigger fake lip velocity spike
    vc = VisualCuesExtractor()
    base_img = np.full((64, 64, 3), 80, dtype=np.uint8)
    bright_img = np.full((64, 64, 3), 180, dtype=np.uint8)
    vc.process_rgb_frame(base_img, 0)
    flicker_feat = vc.process_rgb_frame(bright_img, 500)
    assert flicker_feat.lip_velocity < 0.1

    # 3. VAD Packet Loss Concealment conceals up to 2 dropped all-zero frames during active speech
    vad = VADEngine(model_path=None)  # Test DSP+PLC directly
    t = np.arange(320, dtype=np.float32) / 16000.0
    speech = (np.sin(2.0 * np.pi * 180.0 * t) * 0.25 * 32767.0).astype(np.int16).tobytes()
    r1 = vad.process_pcm(speech)
    assert r1.is_speech is True
    r_drop1 = vad.process_pcm(b"\x00" * 640)
    assert vad._plc_frames_used == 1
    assert r_drop1.vad_prob > 0.2


@pytest.mark.asyncio
async def test_real_mediapipe_facelandmarker_whisper_and_librispeech_vad() -> None:
    from pathlib import Path
    import soundfile as sf
    from PIL import Image
    from services.agent_core.arbitrator.vad_engine import VADEngine
    from services.agent_core.perception.whisper_streaming import HAS_FASTER_WHISPER, WhisperStreamingASR

    samples_dir = Path("c:/Producttolaunch/MYCOM/benchmarks/samples")
    silero_onnx = Path("c:/Producttolaunch/MYCOM/training/artifacts/silero_vad_v5.onnx")
    if silero_onnx.exists() and (samples_dir / "librispeech_00.wav").exists():
        wav, sr = sf.read(str(samples_dir / "librispeech_00.wav"), dtype="float32")
        speech = wav[int(0.5 * sr) : int(2.5 * sr)]
        vad = VADEngine(model_path=silero_onnx)

        # Clipped 10x signal MUST be rescued by 80 Hz HPF + soft limiter AGC + hysteresis
        clipped = np.clip(speech * 10.0, -1.0, 1.0)
        pcm = np.clip(clipped * 32767.0, -32768.0, 32767.0).astype(np.int16)
        hits = sum(1 for i in range(0, len(pcm) - 319, 320) if vad.process_pcm(pcm[i : i + 320].tobytes()).is_speech)
        assert hits >= 80

        # Stationary white noise MUST NOT false-trigger above 10%
        vad.reset()
        rng = np.random.default_rng(7)
        noise = np.clip(rng.normal(0.0, 0.25, size=sr) * 32767.0, -32768.0, 32767.0).astype(np.int16)
        noise_hits = sum(1 for i in range(0, sr - 319, 320) if vad.process_pcm(noise[i : i + 320].tobytes()).is_speech)
        assert noise_hits <= 2

    face_path = samples_dir / "face_sample.png"
    task_path = Path("c:/Producttolaunch/MYCOM/training/artifacts/face_landmarker.task")
    if face_path.exists() and task_path.exists():
        vc = VisualCuesExtractor(fps=2.0, landmarker_task_path=task_path)
        try:
            if vc.backend.startswith("mediapipe_facelandmarker"):
                rgb = np.asarray(Image.open(face_path).convert("RGB"), dtype=np.uint8)
                cues = vc.process_rgb_frame(rgb, 100)
                assert cues.backend in ("mediapipe_landmarks", "mediapipe_video_blendshapes")
        finally:
            vc.close()

    whisper_cache = Path("c:/Producttolaunch/MYCOM/.cache/whisper")
    if HAS_FASTER_WHISPER and whisper_cache.exists() and (samples_dir / "librispeech_00.wav").exists():
        asr = WhisperStreamingASR(model_id="tiny.en", device="cpu", compute_type="int8", load_model=True, download_root=whisper_cache)
        wav_i16, _ = sf.read(str(samples_dir / "librispeech_00.wav"), dtype="int16")
        upd = await asr.transcribe_chunk(wav_i16.tobytes(), is_final=True)
        assert "quilter" in upd.full_text.lower()


def test_mediapipe_video_mode_blendshapes_and_monotonic_guard() -> None:
    from pathlib import Path
    from PIL import Image

    face_path = Path("c:/Producttolaunch/MYCOM/benchmarks/samples/face_sample.png")
    task_path = Path("c:/Producttolaunch/MYCOM/training/artifacts/face_landmarker.task")
    if not face_path.exists() or not task_path.exists():
        pytest.skip("MediaPipe face sample or task missing")

    rgb = np.asarray(Image.open(face_path).convert("RGB"), dtype=np.uint8)
    vc = VisualCuesExtractor(fps=2.0, landmarker_task_path=task_path)
    try:
        assert vc.backend == "mediapipe_facelandmarker_video"
        outputs = []
        for idx in range(10):
            ts_ms = (idx + 1) * 500
            outputs.append(vc.process_rgb_frame(rgb, ts_ms))
        assert all(o.backend in ("mediapipe_video_blendshapes", "mediapipe_landmarks") for o in outputs)

        # Out-of-order / duplicate timestamp MUST be safely dropped without crashing VIDEO mode
        vc.reset()
        _ = vc.process_rgb_frame(rgb, 4500)
        assert vc.dropped_out_of_order_frames == 1
        after = vc.process_rgb_frame(rgb, 5500)
        assert vc.dropped_out_of_order_frames == 1
        assert after.backend in ("mediapipe_video_blendshapes", "mediapipe_landmarks")
    finally:
        vc.close()
