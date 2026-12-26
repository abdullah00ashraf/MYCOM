"""Whisper-large-v3-turbo / Moonshine chunked streaming ASR adapter."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import structlog

from services.agent_core.perception.base_asr import (
    BaseStreamingASR,
    LocalAgreementBuffer,
    TranscriptUpdate,
)

logger = structlog.get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WHISPER_CACHE = PROJECT_ROOT / ".cache" / "whisper"
HAS_FASTER_WHISPER = importlib.util.find_spec("faster_whisper") is not None

_HALLUCINATION_PHRASES = frozenset({
    "thank you",
    "thank you very much",
    "thanks for watching",
    "thanks",
    "very cool",
    "on the top",
    "bye",
    "bye bye",
    "you",
    "subtitles by",
    "amara org",
    "okay",
    "ok",
    "yeah",
})


def _segment_voiced_stats(samples: np.ndarray, sample_rate_hz: int = 16000) -> tuple[int, float]:
    """Counts 20ms active windows (>= 0.010 RMS) and returns `(count, mean_active_rms)`."""
    frame_len = max(1, int(sample_rate_hz * 0.02))
    active_rms_vals: list[float] = []
    for start in range(0, samples.size, frame_len):
        win = samples[start : start + frame_len]
        if win.size < max(80, frame_len // 2):
            continue
        r = float(np.sqrt(np.mean(win * win) + 1e-12))
        if r >= 0.010:
            active_rms_vals.append(r)
    if not active_rms_vals:
        return 0, 0.0
    return len(active_rms_vals), float(np.mean(active_rms_vals))


def _filter_whisper_segments(segments: Any, samples: np.ndarray, sample_rate_hz: int = 16000) -> str:
    """Rejects Whisper ambient/echo hallucinations using segment confidence and speech energy."""
    voiced_count, mean_active_rms = _segment_voiced_stats(samples, sample_rate_hz=sample_rate_hz)
    accepted: list[str] = []

    for seg in segments:
        raw_text = str(getattr(seg, "text", "") or "").strip()
        if not raw_text:
            continue

        no_speech = getattr(seg, "no_speech_prob", None)
        avg_logprob = getattr(seg, "avg_logprob", None)
        comp_ratio = getattr(seg, "compression_ratio", None)

        # Apply strict acoustics + confidence checks when real faster-whisper metadata is present
        if no_speech is not None or avg_logprob is not None:
            if voiced_count < 2 or mean_active_rms < 0.011:
                continue
            if isinstance(no_speech, (int, float)) and float(no_speech) > 0.55:
                continue
            if isinstance(avg_logprob, (int, float)) and float(avg_logprob) < -1.05:
                continue
            if isinstance(comp_ratio, (int, float)) and float(comp_ratio) > 2.30:
                continue

            norm = re.sub(r"[^a-z0-9\s]", "", raw_text.lower()).strip()
            if norm in _HALLUCINATION_PHRASES:
                high_conf_voice = (
                    voiced_count >= 5
                    and mean_active_rms >= 0.024
                    and (not isinstance(no_speech, (int, float)) or float(no_speech) < 0.25)
                    and (not isinstance(avg_logprob, (int, float)) or float(avg_logprob) > -0.60)
                )
                if not high_conf_voice:
                    continue

        accepted.append(raw_text)

    return " ".join(accepted).strip()


class WhisperStreamingASR(BaseStreamingASR):
    """Streaming chunked ASR powered by faster-whisper + LocalAgreement-2 stabilization."""

    def __init__(
        self,
        model_id: str = "tiny.en",
        device: str = "cpu",
        compute_type: str = "int8",
        sample_rate_hz: int = 16000,
        local_agreement_k: int = 2,
        language: str = "en",
        load_model: bool = False,
        download_root: str | Path | None = None,
        decode_interval_ms: float = 240.0,
        max_buffer_sec: float = 8.0,
        shared_model: Any | None = None,
        cpu_threads: int = 2,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.compute_type = compute_type
        self.sample_rate_hz = sample_rate_hz
        self.language = language
        self.download_root = Path(download_root) if download_root is not None else DEFAULT_WHISPER_CACHE
        self.decode_interval_ms = max(20.0, float(decode_interval_ms))
        self.max_buffer_bytes = max(3200, int(max_buffer_sec * sample_rate_hz * 2))
        self.cpu_threads = max(1, int(cpu_threads))
        self._agreement = LocalAgreementBuffer(k=local_agreement_k)
        self._pcm_buffer = bytearray()
        self._model = shared_model
        self._decode_lock = asyncio.Lock()
        self._last_decode_ms: float = 0.0
        self._last_hypothesis_text: str = ""

        if self._model is None and load_model and HAS_FASTER_WHISPER:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            self.download_root.mkdir(parents=True, exist_ok=True)
            self._model = WhisperModel(
                model_id,
                device=device,
                compute_type=compute_type,
                cpu_threads=self.cpu_threads,
                download_root=str(self.download_root),
            )
            logger.info("faster_whisper_loaded", model_id=model_id, device=device, compute_type=compute_type, cpu_threads=self.cpu_threads)

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    @property
    def has_audio(self) -> bool:
        return len(self._pcm_buffer) >= int(0.16 * self.sample_rate_hz) * 2

    def reset(self) -> None:
        self._pcm_buffer.clear()
        self._agreement.reset()
        self._last_decode_ms = 0.0
        self._last_hypothesis_text = ""

    def feed_external_hypothesis(self, hypothesis: str, is_final: bool = False) -> TranscriptUpdate:
        """Accepts a hypothesis string (e.g. Web Speech API or test stream) into LocalAgreement-2."""
        t0 = time.perf_counter_ns()
        update = self._agreement.push_hypothesis(hypothesis, is_final=is_final)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return TranscriptUpdate(
            committed_text=update.committed_text,
            hypothesis_text=update.hypothesis_text,
            is_final=update.is_final,
            latency_ms=round(elapsed_ms, 3),
        )

    def append_pcm_only(self, pcm_s16le: bytes) -> None:
        """Appends 16 kHz PCM into bounded rolling buffer without scheduling Whisper decode."""
        if pcm_s16le:
            self._pcm_buffer.extend(pcm_s16le)
            if len(self._pcm_buffer) > self.max_buffer_bytes:
                trim = len(self._pcm_buffer) - self.max_buffer_bytes
                trim += trim % 2
                del self._pcm_buffer[:trim]

    def ready_for_partial_decode(self) -> bool:
        """Returns True when buffered audio exceeds min window and decode stride has elapsed."""
        if self._model is None or not self.has_audio or self._decode_lock.locked():
            return False
        now_ms = time.monotonic() * 1000.0
        return self._last_decode_ms == 0.0 or (now_ms - self._last_decode_ms) >= self.decode_interval_ms

    async def transcribe_chunk(self, pcm_s16le: bytes, is_final: bool = False) -> TranscriptUpdate:
        t0 = time.perf_counter_ns()
        self.append_pcm_only(pcm_s16le)

        if self._model is None:
            # No local Whisper weights mounted; emit stabilized state without fabricating words
            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            return TranscriptUpdate(
                committed_text=self._agreement.committed_text,
                hypothesis_text="",
                is_final=is_final,
                latency_ms=round(elapsed_ms, 3),
            )

        audio = np.frombuffer(bytes(self._pcm_buffer), dtype=np.int16).astype(np.float32) / 32768.0
        if audio.size < int(0.16 * self.sample_rate_hz) and not is_final:
            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            return TranscriptUpdate(
                committed_text=self._agreement.committed_text,
                hypothesis_text=self._last_hypothesis_text,
                is_final=False,
                latency_ms=round(elapsed_ms, 3),
            )

        now_ms = time.monotonic() * 1000.0
        if not is_final and (
            self._decode_lock.locked()
            or (self._last_decode_ms > 0.0 and (now_ms - self._last_decode_ms) < self.decode_interval_ms)
        ):
            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            return TranscriptUpdate(
                committed_text=self._agreement.committed_text,
                hypothesis_text=self._last_hypothesis_text,
                is_final=False,
                latency_ms=round(elapsed_ms, 3),
            )

        def _run_whisper(samples: np.ndarray) -> str:
            assert self._model is not None
            segments, _ = self._model.transcribe(
                samples,
                language=self.language,
                beam_size=1,
                vad_filter=False,
                condition_on_previous_text=False,
                no_speech_threshold=0.55,
                log_prob_threshold=-1.05,
            )
            return _filter_whisper_segments(segments, samples, sample_rate_hz=self.sample_rate_hz)

        async with self._decode_lock:
            self._last_decode_ms = time.monotonic() * 1000.0
            snap = np.frombuffer(bytes(self._pcm_buffer), dtype=np.int16).astype(np.float32) / 32768.0
            if snap.size == 0:
                return TranscriptUpdate(
                    committed_text=self._agreement.committed_text,
                    hypothesis_text=self._last_hypothesis_text,
                    is_final=is_final,
                    latency_ms=round((time.perf_counter_ns() - t0) / 1_000_000.0, 3),
                )
            hypothesis = await asyncio.to_thread(_run_whisper, snap)
            update = self._agreement.push_hypothesis(hypothesis, is_final=is_final)
            self._last_hypothesis_text = update.hypothesis_text
            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            return TranscriptUpdate(
                committed_text=update.committed_text,
                hypothesis_text=update.hypothesis_text,
                is_final=update.is_final,
                latency_ms=round(elapsed_ms, 3),
            )
