"""Silero VAD v5 ONNX streaming frame inference with calibrated spectral-band fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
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

    Loads Silero VAD v5 ONNX when present at `model_path`. When no ONNX checkpoint
    is mounted locally, runs a deterministic speech-band (300-3400 Hz) log-energy
    and adaptive noise-floor detector so unit tests and CPU runs behave reproducibly.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        sample_rate_hz: int = 16000,
        frame_duration_ms: int = 20,
        speech_threshold: float = 0.50,
    ) -> None:
        self.sample_rate_hz = sample_rate_hz
        self.frame_duration_ms = frame_duration_ms
        self.speech_threshold = speech_threshold
        self._session: ort.InferenceSession | None = None
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)
        self._backend = "spectral_band_dsp"

        self._noise_floor_rms = 0.008
        self._speech_duration_ms = 0.0
        self._silence_duration_ms = 0.0
        self._hangover_frames = 0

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
        self._speech_duration_ms = 0.0
        self._silence_duration_ms = 0.0
        self._hangover_frames = 0
        self._noise_floor_rms = 0.008

    def process_pcm(self, pcm_s16le: bytes) -> VADFrameResult:
        """Processes a PCM s16le byte chunk and updates speech/silence durations."""
        if not pcm_s16le:
            return self._update_timers(0.0)

        samples = np.frombuffer(pcm_s16le, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size == 0:
            return self._update_timers(0.0)

        if self._session is not None:
            prob = self._infer_onnx(samples)
        else:
            prob = self._infer_spectral_dsp(samples)

        return self._update_timers(prob)

    def _infer_onnx(self, samples: np.ndarray) -> float:
        # Silero v5 expects 512 samples (32ms) at 16kHz with 64-sample context
        if samples.size < 512:
            padded = np.zeros(512, dtype=np.float32)
            padded[-samples.size :] = samples
            chunk = padded.reshape(1, -1)
        else:
            chunk = samples[:512].reshape(1, -1)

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
        prob = float(np.squeeze(outputs[0]))
        if len(outputs) > 1:
            self._state = outputs[1]
        return float(np.clip(prob, 0.0, 1.0))

    def _infer_spectral_dsp(self, samples: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))

        # Speech band energy concentration in [300 Hz, 3400 Hz]
        windowed = samples * np.hanning(samples.size)
        spectrum = np.abs(np.fft.rfft(windowed))
        freqs = np.fft.rfftfreq(samples.size, d=1.0 / self.sample_rate_hz)

        total_power = float(np.sum(spectrum * spectrum) + 1e-12)
        speech_mask = (freqs >= 250.0) & (freqs <= 3500.0)
        speech_power = float(np.sum((spectrum[speech_mask]) ** 2))
        band_ratio = speech_power / total_power

        # Zero-crossing rate check: pure broadband static noise has ZCR > 0.45
        zcr = float(np.mean(np.abs(np.diff(np.signbit(samples)))))

        # Asymmetric adaptive noise floor update (tracks slow downward, very slow upward)
        if rms < self._noise_floor_rms:
            self._noise_floor_rms = 0.85 * self._noise_floor_rms + 0.15 * rms
        elif rms < self._noise_floor_rms * 2.0:
            self._noise_floor_rms = 0.98 * self._noise_floor_rms + 0.02 * rms

        snr_ratio = rms / max(self._noise_floor_rms, 0.003)
        # Logistic scoring combining SNR over floor, speech-band ratio, and non-hiss ZCR
        zcr_penalty = 2.5 if zcr > 0.42 else 0.0
        raw_logit = 1.65 * (snr_ratio - 2.3) + 2.2 * (band_ratio - 0.35) - zcr_penalty
        prob = 1.0 / (1.0 + float(np.exp(-np.clip(raw_logit, -20.0, 20.0))))
        if rms < 0.004:
            prob = min(prob, 0.08)
        return float(np.clip(prob, 0.0, 1.0))

    def _update_timers(self, prob: float) -> VADFrameResult:
        is_speech = prob >= self.speech_threshold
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
