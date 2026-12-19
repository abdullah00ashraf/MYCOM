"""Whisper-large-v3-turbo / Moonshine chunked streaming ASR adapter."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
import time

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
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.compute_type = compute_type
        self.sample_rate_hz = sample_rate_hz
        self.language = language
        self.download_root = Path(download_root) if download_root is not None else DEFAULT_WHISPER_CACHE
        self._agreement = LocalAgreementBuffer(k=local_agreement_k)
        self._pcm_buffer = bytearray()
        self._model = None

        if load_model and HAS_FASTER_WHISPER:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            self.download_root.mkdir(parents=True, exist_ok=True)
            self._model = WhisperModel(
                model_id,
                device=device,
                compute_type=compute_type,
                download_root=str(self.download_root),
            )
            logger.info("faster_whisper_loaded", model_id=model_id, device=device, compute_type=compute_type)

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    def reset(self) -> None:
        self._pcm_buffer.clear()
        self._agreement.reset()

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

    async def transcribe_chunk(self, pcm_s16le: bytes, is_final: bool = False) -> TranscriptUpdate:
        t0 = time.perf_counter_ns()
        if pcm_s16le:
            self._pcm_buffer.extend(pcm_s16le)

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
                hypothesis_text="",
                is_final=False,
                latency_ms=round(elapsed_ms, 3),
            )

        def _run_whisper() -> str:
            assert self._model is not None
            segments, _ = self._model.transcribe(
                audio,
                language=self.language,
                beam_size=1,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            return " ".join(seg.text.strip() for seg in segments).strip()

        hypothesis = await asyncio.to_thread(_run_whisper)
        update = self._agreement.push_hypothesis(hypothesis, is_final=is_final)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return TranscriptUpdate(
            committed_text=update.committed_text,
            hypothesis_text=update.hypothesis_text,
            is_final=update.is_final,
            latency_ms=round(elapsed_ms, 3),
        )
