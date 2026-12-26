"""Silero VAD v5 ONNX streaming inference with 80 Hz HPF, soft-limiter AGC, and hysteresis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import butter, sosfilt, sosfilt_zi
import structlog

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class VADFrameResult:
    vad_prob: float
    is_speech: bool
    speech_duration_ms: float
    silence_duration_ms: float
    backend: str


class VADEngine:
    """Streaming Voice Activity Detector running on 20 ms 16 kHz PCM frames.

    Applies a causal 80 Hz Butterworth high-pass filter and soft-limiter / AGC
    ahead of contiguous 512-sample (32 ms + 64-sample context) Silero v5 ONNX
    inference windows, carrying dual-threshold hysteresis (`speech_threshold` /
    `stop_threshold`) across non-boundary 20 ms ticks.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        sample_rate_hz: int = 16000,
        frame_duration_ms: int = 20,
        speech_threshold: float = 0.50,
        stop_threshold: float = 0.30,
    ) -> None:
        self.sample_rate_hz = sample_rate_hz
        self.frame_duration_ms = frame_duration_ms
        self.speech_threshold = speech_threshold
        self.stop_threshold = min(speech_threshold, stop_threshold)
        self._session: ort.InferenceSession | None = None
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)
        self._sample_accum = np.zeros(0, dtype=np.float32)
        self._last_onnx_prob = 0.0
        self._backend = "spectral_band_dsp"

        # Causal 80 Hz high-pass filter (removes DC & low rumble before Silero / AGC)
        self._hp_sos = butter(2, 80.0, btype="highpass", fs=float(self.sample_rate_hz), output="sos")
        self._hp_zi = sosfilt_zi(self._hp_sos).astype(np.float64) * 0.0

        # Pre-VAD AGC / soft-limiter state
        self._agc_rms = 0.12
        self._noise_floor_rms = 0.008
        self._speech_duration_ms = 0.0
        self._silence_duration_ms = 0.0
        self._in_speech = False
        self._hangover_frames = 0
        self._last_good_samples: np.ndarray | None = None
        self._plc_frames_used = 0

        if model_path is not None:
            resolved = Path(model_path)
            if resolved.exists() and resolved.is_file():
                try:
                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = 1
                    opts.inter_op_num_threads = 1
                    self._session = ort.InferenceSession(
                        str(resolved),
                        sess_options=opts,
                        providers=["CPUExecutionProvider"],
                    )
                    self._backend = "silero_v5_onnx"
                    logger.info("vad_silero_onnx_loaded", path=str(resolved))
                except Exception as exc:
                    logger.warning("vad_onnx_load_failed_fallback_dsp", path=str(resolved), error=str(exc))
                    self._session = None

    @property
    def backend(self) -> str:
        return self._backend

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)
        self._sample_accum = np.zeros(0, dtype=np.float32)
        self._last_onnx_prob = 0.0
        self._hp_zi = sosfilt_zi(self._hp_sos).astype(np.float64) * 0.0
        self._agc_rms = 0.12
        self._speech_duration_ms = 0.0
        self._silence_duration_ms = 0.0
        self._in_speech = False
        self._hangover_frames = 0
        self._noise_floor_rms = 0.008
        self._last_good_samples = None
        self._plc_frames_used = 0

    def process_pcm(self, pcm_s16le: bytes) -> VADFrameResult:
        """Processes a PCM s16le byte chunk and updates speech/silence durations."""
        if not pcm_s16le:
            return self._update_timers(0.0)

        samples = np.frombuffer(pcm_s16le, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size == 0:
            return self._update_timers(0.0)

        # Packet Loss Concealment (PLC): conceal up to 2 consecutive zero-filled dropped packets during speech
        if float(np.max(np.abs(samples))) == 0.0 and self._in_speech and self._last_good_samples is not None:
            if self._plc_frames_used < 2 and self._last_good_samples.size == samples.size:
                self._plc_frames_used += 1
                samples = self._last_good_samples * (0.75 ** self._plc_frames_used)
        else:
            self._plc_frames_used = 0
            self._last_good_samples = samples.copy()

        conditioned = self._condition_audio(samples)

        if self._session is not None:
            prob, evaluated_chunk = self._infer_onnx(conditioned)
            return self._update_timers(prob, evaluated_chunk=evaluated_chunk)

        prob = self._infer_spectral_dsp(conditioned)
        return self._update_timers(prob, evaluated_chunk=True)

    def _condition_audio(self, samples: np.ndarray) -> np.ndarray:
        """Applies causal 80 Hz high-pass filtering and soft-limiter / AGC conditioning."""
        filtered, self._hp_zi = sosfilt(self._hp_sos, samples.astype(np.float64), zi=self._hp_zi)
        x = filtered.astype(np.float32)
        if x.size == 0:
            return x

        raw_peak = float(np.max(np.abs(samples)))
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))

        # Preserve quiet room/hum floor so stationary background noise & laptop fan never trigger false speech
        if rms < 0.009:
            return x

        # Soft-limit clipped or overdriven mics before envelope normalization
        if raw_peak >= 0.85 or rms > 0.25:
            x = (np.tanh(x * 1.4) / np.tanh(1.4)).astype(np.float32)
            rms = float(np.sqrt(np.mean(x * x) + 1e-12))

        # Smooth AGC toward nominal speech RMS (~0.16) with conservative bounds
        target_rms = 0.16
        self._agc_rms = 0.80 * self._agc_rms + 0.20 * max(rms, 0.02)
        desired_gain = target_rms / max(self._agc_rms, 0.02)
        gain = float(np.clip(desired_gain, 0.35, 2.2))

        # Avoid boosting weak ambient sound or high-flatness broadband noise into false speech
        if rms < 0.020 and gain > 1.35:
            gain = 1.35
        elif rms > 0.04 and gain > 1.0:
            gain = min(gain, 1.4)

        scaled = x * gain
        return (np.tanh(scaled / 0.88) * 0.88).astype(np.float32)

    def _infer_onnx(self, samples: np.ndarray) -> tuple[float, bool]:
        """Accumulates 20 ms chunks into contiguous 512-sample Silero v5 windows.

        Returns `(prob, evaluated_chunk)` so non-boundary 20 ms ticks carry hysteresis
        state cleanly instead of resetting intermediate decisions to False.
        """
        assert self._session is not None
        self._sample_accum = np.concatenate([self._sample_accum, samples])

        if self._sample_accum.size < 512:
            return self._last_onnx_prob, False

        latest_prob = self._last_onnx_prob
        while self._sample_accum.size >= 512:
            chunk = self._sample_accum[:512].reshape(1, -1)
            self._sample_accum = self._sample_accum[512:]

            inp = np.concatenate([self._context, chunk], axis=1)
            self._context = chunk[:, -64:]
            outputs = self._session.run(
                None,
                {
                    "input": inp.astype(np.float32),
                    "state": self._state,
                    "sr": np.array(self.sample_rate_hz, dtype=np.int64),
                },
            )
            latest_prob = float(np.squeeze(outputs[0]))
            if len(outputs) > 1:
                self._state = outputs[1]

        self._last_onnx_prob = float(np.clip(latest_prob, 0.0, 1.0))
        return self._last_onnx_prob, True

    def _infer_spectral_dsp(self, samples: np.ndarray) -> float:
        """Fallback DSP detector incorporating spectral flatness to reject coughs/white noise."""
        rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))

        windowed = samples * np.hanning(samples.size)
        spectrum = np.abs(np.fft.rfft(windowed)) + 1e-9
        freqs = np.fft.rfftfreq(samples.size, d=1.0 / self.sample_rate_hz)

        power = spectrum * spectrum
        total_power = float(np.sum(power) + 1e-12)
        speech_mask = (freqs >= 250.0) & (freqs <= 3500.0)
        speech_power = float(np.sum(power[speech_mask]))
        band_ratio = speech_power / total_power

        speech_band_pow = power[speech_mask]
        if speech_band_pow.size > 0:
            geo_mean = float(np.exp(np.mean(np.log(speech_band_pow + 1e-12))))
            arith_mean = float(np.mean(speech_band_pow) + 1e-12)
            spectral_flatness = geo_mean / arith_mean
        else:
            spectral_flatness = 1.0

        zcr = float(np.mean(np.abs(np.diff(np.signbit(samples)))))

        if rms < self._noise_floor_rms:
            self._noise_floor_rms = 0.85 * self._noise_floor_rms + 0.15 * rms
        elif rms < self._noise_floor_rms * 2.0:
            self._noise_floor_rms = 0.98 * self._noise_floor_rms + 0.02 * rms

        snr_ratio = min(6.0, rms / max(self._noise_floor_rms, 0.003))
        zcr_penalty = 2.5 if zcr > 0.42 else 0.0
        flatness_penalty = 3.5 * max(0.0, spectral_flatness - 0.35)
        raw_logit = 1.45 * (snr_ratio - 2.3) + 2.0 * (band_ratio - 0.35) - zcr_penalty - flatness_penalty
        prob = 1.0 / (1.0 + float(np.exp(-np.clip(raw_logit, -20.0, 20.0))))
        if rms < 0.004:
            prob = min(prob, 0.08)
        return float(np.clip(prob, 0.0, 1.0))

    def _update_timers(self, prob: float, evaluated_chunk: bool = True) -> VADFrameResult:
        if evaluated_chunk:
            if self._in_speech:
                if prob < self.stop_threshold:
                    self._in_speech = False
            else:
                if prob >= self.speech_threshold:
                    self._in_speech = True

        is_speech = self._in_speech
        if is_speech:
            self._speech_duration_ms += self.frame_duration_ms
            self._silence_duration_ms = 0.0
            self._hangover_frames = 2
        else:
            self._silence_duration_ms += self.frame_duration_ms
            if self._hangover_frames > 0:
                self._hangover_frames -= 1
            else:
                self._speech_duration_ms = 0.0

        return VADFrameResult(
            vad_prob=prob,
            is_speech=is_speech,
            speech_duration_ms=self._speech_duration_ms,
            silence_duration_ms=self._silence_duration_ms,
            backend=self._backend,
        )