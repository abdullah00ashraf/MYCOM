"""Multimodal Turn Arbitrator Decision Fusion implementing Section 5.1 & SOFT_CORRECTION."""

from __future__ import annotations

import math
import re
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from services.agent_core.arbitrator.eou_classifier import EOUClassifier
from services.agent_core.arbitrator.prosody_analyzer import ProsodyFeatures
from services.agent_core.arbitrator.vad_engine import VADFrameResult
from services.agent_core.arbitrator.visual_cues import VisualCueFeatures
from services.agent_core.config import ArbitratorSettings
from services.agent_core.schemas import (
    ActionDirective,
    AgentSpeechState,
    ArbitrationSignals,
    PitchContour,
    TurnArbitrationDecision,
    TurnClassification,
)


def _sigmoid(x: float) -> float:
    x_clamped = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x_clamped))


def _compile_word_boundary_pattern(terms: tuple[str, ...]) -> re.Pattern[str] | None:
    cleaned = [re.escape(t.strip()) for t in terms if t.strip()]
    if not cleaned:
        return None
    return re.compile(r"\b(?:" + "|".join(cleaned) + r")\b", flags=re.IGNORECASE)


_SOFT_CORRECTION_PATTERN = re.compile(
    r"\b(?:i mean|sorry i meant|or rather|make that|change that to|actually make it)\b",
    flags=re.IGNORECASE,
)


class DecisionFusion:
    """Routes signals into BACKCHANNEL | THINKING_PAUSE | SOFT_CORRECTION | HARD_BARGE_IN | END_OF_TURN."""

    def __init__(
        self,
        settings: ArbitratorSettings | None = None,
        eou_classifier: EOUClassifier | None = None,
    ) -> None:
        self.settings = settings or ArbitratorSettings()
        self.eou = eou_classifier or EOUClassifier()
        self._onnx_session: ort.InferenceSession | None = None

        self._stop_pattern = _compile_word_boundary_pattern(self.settings.imperative_stops)
        self._backchannel_pattern = _compile_word_boundary_pattern(self.settings.backchannel_affirmations)

        if self.settings.onnx_classifier_enabled:
            onnx_path = Path(self.settings.onnx_classifier_path)
            if onnx_path.exists() and onnx_path.is_file():
                try:
                    self._onnx_session = ort.InferenceSession(
                        str(onnx_path),
                        providers=["CPUExecutionProvider"],
                    )
                except Exception:
                    self._onnx_session = None

    def compute_interrupt_score(
        self,
        vad_prob: float,
        speech_duration_ms: float,
        rel_energy: float,
        lip_velocity: float,
        head_nod_prob: float,
    ) -> float:
        """Section 5.1 Interrupt Score I(t):

        I(t) = w1*P_vad + w2*sigmoid((d - tau_bc)/kappa) + w3*norm(E_rel) + w4*V_lip - w5*P_nod
        """
        w = self.settings.interrupt_score
        duration_term = _sigmoid((speech_duration_ms - w.tau_bc_ms) / max(w.kappa_ms, 1.0))
        energy_norm = min(1.0, max(0.0, rel_energy / max(w.energy_ratio_cap, 1e-3)))

        raw = (
            w.w1_vad * vad_prob
            + w.w2_duration * duration_term
            + w.w3_energy * energy_norm
            + w.w4_lip_motion * lip_velocity
            - w.w5_nod_suppression * head_nod_prob
        )
        return float(max(0.0, min(1.25, raw)))

    def compute_eot_score(
        self,
        eou_prob: float,
        falling_pitch_prob: float,
        gaze_aversion_prob: float,
    ) -> float:
        """Section 5.1 End-of-Turn Score EOT(t):

        EOT(t) = alpha*P_eou + beta*P_falling_pitch + gamma*(1 - P_gaze_averted)
        """
        e = self.settings.eot_score
        score = (
            e.alpha_eou * eou_prob
            + e.beta_falling_pitch * falling_pitch_prob
            + e.gamma_gaze_engaged * (1.0 - max(0.0, min(1.0, gaze_aversion_prob)))
        )
        return float(max(0.0, min(1.0, score)))

    def evaluate(
        self,
        agent_state: AgentSpeechState,
        vad: VADFrameResult,
        prosody: ProsodyFeatures,
        visual: VisualCueFeatures | None = None,
        transcript: str = "",
        timestamp_ms: int | None = None,
    ) -> TurnArbitrationDecision | None:
        """Evaluates multimodal cues and emits a TurnArbitrationDecision when a threshold triggers."""
        ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
        vis = visual or VisualCueFeatures(
            lip_aperture_ratio=0.0,
            lip_velocity=0.0,
            gaze_averted=False,
            gaze_aversion_prob=0.0,
            head_nod_detected=False,
            head_nod_prob=0.0,
            backend="none",
        )

        eou_prob = self.eou.score_utterance(transcript, silence_ms=vad.silence_duration_ms)
        cleaned_text = transcript.strip()

        if agent_state == AgentSpeechState.SPEAKING:
            return self._evaluate_while_agent_speaking(
                vad=vad,
                prosody=prosody,
                vis=vis,
                eou_prob=eou_prob,
                text=cleaned_text,
                ts=ts,
            )

        return self._evaluate_while_agent_listening(
            vad=vad,
            prosody=prosody,
            vis=vis,
            eou_prob=eou_prob,
            text=cleaned_text,
            ts=ts,
        )

    _PURE_BACKCHANNEL_TOKENS = frozenset({
        "uh", "huh", "uh-huh", "mm", "hmm", "mm-hmm", "mhm",
        "yeah", "yes", "yep", "ok", "okay", "right", "sure",
        "i", "see", "got", "it", "alright", "exactly", "indeed",
    })

    def _is_pure_backchannel_phrase(self, text: str) -> bool:
        if not text:
            return False
        tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9'-]+", text)]
        if not tokens or len(tokens) > 4:
            return False
        if self._stop_pattern and self._stop_pattern.search(text):
            return False
        if _SOFT_CORRECTION_PATTERN.search(text):
            return False
        return all(tok in self._PURE_BACKCHANNEL_TOKENS for tok in tokens)

    def _evaluate_while_agent_speaking(
        self,
        vad: VADFrameResult,
        prosody: ProsodyFeatures,
        vis: VisualCueFeatures,
        eou_prob: float,
        text: str,
        ts: int,
    ) -> TurnArbitrationDecision | None:
        has_stop_token = bool(text and self._stop_pattern and self._stop_pattern.search(text))
        has_affirmative = bool(text and self._backchannel_pattern and self._backchannel_pattern.search(text))
        has_soft_correction = bool(text and _SOFT_CORRECTION_PATTERN.search(text))
        pure_backchannel = self._is_pure_backchannel_phrase(text) and vad.speech_duration_ms <= 1200.0

        # Gate on active speech, visual nod, or live-energy imperative stop (avoids 32ms VAD window lag on "wait"/"stop")
        live_stop_onset = has_stop_token and prosody.rel_energy >= 1.4
        if not vad.is_speech and not vis.head_nod_detected and not live_stop_onset:
            return None

        interrupt_score = self.compute_interrupt_score(
            vad_prob=vad.vad_prob,
            speech_duration_ms=vad.speech_duration_ms,
            rel_energy=prosody.rel_energy,
            lip_velocity=vis.lip_velocity,
            head_nod_prob=vis.head_nod_prob,
        )

        if self._onnx_session is not None:
            interrupt_score = self._blend_onnx_interrupt(
                base_score=interrupt_score,
                vad=vad,
                prosody=prosody,
                vis=vis,
                eou_prob=eou_prob,
            )

        w = self.settings.interrupt_score
        if pure_backchannel:
            interrupt_score = min(interrupt_score * 0.45, w.theta_backchannel_max - 0.04)
            has_affirmative = True

        signals = ArbitrationSignals(
            vad_prob=vad.vad_prob,
            speech_duration_ms=vad.speech_duration_ms,
            pitch_contour=prosody.contour,
            eou_semantic_prob=eou_prob,
            lip_aperture_ratio=vis.lip_aperture_ratio,
            gaze_averted=vis.gaze_averted,
            head_nod_detected=vis.head_nod_detected,
            rel_energy=prosody.rel_energy,
            interrupt_score=interrupt_score,
            eot_score=0.0,
        )

        if has_stop_token or interrupt_score >= w.theta_hard_barge_in:
            confidence = 0.96 if has_stop_token else min(0.99, max(0.70, interrupt_score))
            return TurnArbitrationDecision(
                timestamp_ms=ts,
                classification=TurnClassification.HARD_BARGE_IN,
                confidence=confidence,
                signals=signals,
                action_directive=ActionDirective.FLUSH_AUDIO_AND_ROLLBACK,
            )

        if has_soft_correction and interrupt_score < w.theta_hard_barge_in:
            return TurnArbitrationDecision(
                timestamp_ms=ts,
                classification=TurnClassification.SOFT_CORRECTION,
                confidence=0.82,
                signals=signals,
                action_directive=ActionDirective.RECONCILE_SOFT_CORRECTION,
            )

        if interrupt_score < w.theta_backchannel_max and (
            has_affirmative
            or vis.head_nod_detected
            or (vad.speech_duration_ms <= w.tau_bc_ms and prosody.contour == PitchContour.FLAT_AFFIRMATIVE)
        ):
            confidence = min(0.98, max(0.65, 1.0 - interrupt_score))
            return TurnArbitrationDecision(
                timestamp_ms=ts,
                classification=TurnClassification.BACKCHANNEL,
                confidence=confidence,
                signals=signals,
                action_directive=ActionDirective.CONTINUE_AGENT_PLAYBACK,
            )

        return None

    def _evaluate_while_agent_listening(
        self,
        vad: VADFrameResult,
        prosody: ProsodyFeatures,
        vis: VisualCueFeatures,
        eou_prob: float,
        text: str,
        ts: int,
    ) -> TurnArbitrationDecision | None:
        if not text:
            return None
        if vad.is_speech:
            return None
        if vad.silence_duration_ms < self.settings.eot_score.min_pause_eval_ms:
            return None

        eot_score = self.compute_eot_score(
            eou_prob=eou_prob,
            falling_pitch_prob=prosody.falling_pitch_prob,
            gaze_aversion_prob=vis.gaze_aversion_prob,
        )

        signals = ArbitrationSignals(
            vad_prob=vad.vad_prob,
            speech_duration_ms=vad.speech_duration_ms,
            pitch_contour=prosody.contour,
            eou_semantic_prob=eou_prob,
            lip_aperture_ratio=vis.lip_aperture_ratio,
            gaze_averted=vis.gaze_averted,
            head_nod_detected=vis.head_nod_detected,
            rel_energy=prosody.rel_energy,
            interrupt_score=0.0,
            eot_score=eot_score,
        )

        if _SOFT_CORRECTION_PATTERN.search(text) and eot_score < self.settings.eot_score.theta_commit:
            return TurnArbitrationDecision(
                timestamp_ms=ts,
                classification=TurnClassification.SOFT_CORRECTION,
                confidence=0.80,
                signals=signals,
                action_directive=ActionDirective.RECONCILE_SOFT_CORRECTION,
            )

        if eot_score >= self.settings.eot_score.theta_commit:
            return TurnArbitrationDecision(
                timestamp_ms=ts,
                classification=TurnClassification.END_OF_TURN,
                confidence=min(0.99, max(0.60, eot_score)),
                signals=signals,
                action_directive=ActionDirective.PROMOTE_SPECULATIVE_STREAM,
            )

        return TurnArbitrationDecision(
            timestamp_ms=ts,
            classification=TurnClassification.THINKING_PAUSE,
            confidence=min(0.95, max(0.55, 1.0 - eot_score)),
            signals=signals,
            action_directive=ActionDirective.TRIGGER_SPECULATIVE_PREFETCH,
        )

    def _blend_onnx_interrupt(
        self,
        base_score: float,
        vad: VADFrameResult,
        prosody: ProsodyFeatures,
        vis: VisualCueFeatures,
        eou_prob: float,
    ) -> float:
        assert self._onnx_session is not None
        features = np.array(
            [[
                vad.vad_prob,
                min(1.0, vad.speech_duration_ms / 1000.0),
                min(1.0, prosody.rel_energy / 4.0),
                prosody.pitch_hz / 400.0,
                max(-1.0, min(1.0, prosody.pitch_slope_hz_per_sec / 100.0)),
                prosody.energy_decay_ratio,
                vis.lip_aperture_ratio,
                vis.lip_velocity,
                1.0 if vis.gaze_averted else 0.0,
                vis.head_nod_prob,
                eou_prob,
                min(1.0, vad.silence_duration_ms / 1000.0),
            ]],
            dtype=np.float32,
        )
        input_name = self._onnx_session.get_inputs()[0].name
        logits = self._onnx_session.run(None, {input_name: features})[0][0]
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)
        onnx_barge_prob = float(probs[2]) if probs.size > 2 else base_score
        alpha = self.settings.onnx_blend_weight
        return (1.0 - alpha) * base_score + alpha * onnx_barge_prob
