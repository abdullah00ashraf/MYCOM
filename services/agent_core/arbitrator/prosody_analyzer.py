"""Lightweight pitch (F0), relative RMS energy, and contour decay analyzer."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from services.agent_core.schemas import PitchContour


@dataclass(frozen=True)
class ProsodyFeatures:
    rms_energy: float
    noise_floor_rms: float
    rel_energy: float
    pitch_hz: float
    pitch_slope_hz_per_sec: float
    falling_pitch_prob: float
    energy_decay_ratio: float
    contour: PitchContour


class ProsodyAnalyzer:
    """Extracts F0 pitch trajectory and normalized acoustic energy from 16 kHz PCM."""

    def __init__(
        self,
        sample_rate_hz: int = 16000,
        frame_duration_ms: int = 20,
        history_frames: int = 12,
    ) -> None:
        self.sample_rate_hz = sample_rate_hz
        self.frame_duration_ms = frame_duration_ms
        self._pitch_history: deque[float] = deque(maxlen=history_frames)
        self._rms_history: deque[float] = deque(maxlen=history_frames)
        self._noise_floor = 0.008

    def reset(self) -> None:
        self._pitch_history.clear()
        self._rms_history.clear()
        self._noise_floor = 0.008

    def analyze_pcm(self, pcm_s16le: bytes) -> ProsodyFeatures:
        if not pcm_s16le:
            return ProsodyFeatures(
                rms_energy=0.0,
                noise_floor_rms=self._noise_floor,
                rel_energy=0.0,
                pitch_hz=0.0,
                pitch_slope_hz_per_sec=0.0,
                falling_pitch_prob=0.0,
                energy_decay_ratio=0.0,
                contour=PitchContour.SILENT,
            )

        samples = np.frombuffer(pcm_s16le, dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))

        if rms < self._noise_floor:
            self._noise_floor = 0.85 * self._noise_floor + 0.15 * rms
        elif rms < self._noise_floor * 1.8:
            self._noise_floor = 0.98 * self._noise_floor + 0.02 * rms

        rel_energy = rms / max(self._noise_floor, 0.003)
        self._rms_history.append(rms)

        pitch_hz = self._estimate_f0_autocorr(samples) if rms >= 0.012 else 0.0
        if pitch_hz > 0.0:
            self._pitch_history.append(pitch_hz)

        slope_hz_sec = self._compute_pitch_slope()
        falling_prob = float(np.clip((-slope_hz_sec) / 85.0, 0.0, 1.0)) if slope_hz_sec < 0 else 0.0
        energy_decay = self._compute_energy_decay()

        if pitch_hz <= 0.0 and rms < 0.012:
            contour = PitchContour.SILENT
        elif slope_hz_sec >= 40.0:
            contour = PitchContour.RISING_INTERROGATIVE
        elif slope_hz_sec <= -30.0:
            contour = PitchContour.FALLING_TERMINAL
        else:
            contour = PitchContour.FLAT_AFFIRMATIVE

        return ProsodyFeatures(
            rms_energy=rms,
            noise_floor_rms=self._noise_floor,
            rel_energy=rel_energy,
            pitch_hz=pitch_hz,
            pitch_slope_hz_per_sec=slope_hz_sec,
            falling_pitch_prob=falling_prob,
            energy_decay_ratio=energy_decay,
            contour=contour,
        )

    def _estimate_f0_autocorr(self, samples: np.ndarray) -> float:
        """Normalized autocorrelation F0 estimator across [65 Hz, 380 Hz]."""
        if samples.size < 160:
            return 0.0
        centered = samples - float(np.mean(samples))
        energy = float(np.dot(centered, centered))
        if energy < 1e-6:
            return 0.0

        min_lag = max(1, int(self.sample_rate_hz / 380.0))
        max_lag = min(samples.size - 2, int(self.sample_rate_hz / 65.0))
        if max_lag <= min_lag:
            return 0.0

        corr = np.correlate(centered, centered, mode="full")[samples.size - 1 :]
        norm = corr[0] + 1e-9
        search_band = corr[min_lag : max_lag + 1] / norm
        if search_band.size == 0:
            return 0.0

        best_idx = int(np.argmax(search_band))
        best_val = float(search_band[best_idx])
        if best_val < 0.32:
            return 0.0

        best_lag = min_lag + best_idx
        return float(self.sample_rate_hz / best_lag)

    def _compute_pitch_slope(self) -> float:
        if len(self._pitch_history) < 3:
            return 0.0
        y = np.asarray(self._pitch_history, dtype=np.float32)
        dt = self.frame_duration_ms / 1000.0
        t = np.arange(y.size, dtype=np.float32) * dt
        t_mean = float(np.mean(t))
        denom = float(np.sum((t - t_mean) ** 2))
        if denom < 1e-9:
            return 0.0
        slope = float(np.sum((t - t_mean) * (y - np.mean(y))) / denom)
        return slope

    def _compute_energy_decay(self) -> float:
        if len(self._rms_history) < 4:
            return 0.0
        arr = np.asarray(self._rms_history, dtype=np.float32)
        peak = float(np.max(arr))
        if peak < 1e-5:
            return 0.0
        tail = float(np.mean(arr[-2:]))
        return float(np.clip(1.0 - (tail / peak), 0.0, 1.0))
