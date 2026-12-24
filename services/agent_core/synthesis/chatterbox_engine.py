"""Chatterbox expressive TTS backend with explicit fallback gating (no silent degradation)."""

from __future__ import annotations

import importlib.util
from collections.abc import AsyncIterator

from services.agent_core.synthesis.base_tts import BaseStreamingTTS, SynthesizedChunk
from services.agent_core.synthesis.kokoro_engine import KokoroEngine

HAS_CHATTERBOX = importlib.util.find_spec("chatterbox") is not None


class ChatterboxEngine(BaseStreamingTTS):
    """Expressive TTS backend requiring `chatterbox` unless `allow_fallback=True` is explicit."""

    def __init__(
        self,
        sample_rate_hz: int = 24000,
        exaggeration: float = 0.5,
        allow_fallback: bool = False,
    ) -> None:
        self.sample_rate_hz = sample_rate_hz
        self.exaggeration = exaggeration
        self.allow_fallback = allow_fallback
        self._fallback: KokoroEngine | None = None

        if not HAS_CHATTERBOX:
            if not allow_fallback:
                raise RuntimeError(
                    "Chatterbox package is not installed; install chatterbox or pass allow_fallback=True explicitly."
                )
            self._fallback = KokoroEngine(sample_rate_hz=sample_rate_hz, load_pipeline=False)

    @property
    def native_available(self) -> bool:
        return HAS_CHATTERBOX

    @property
    def backend_name(self) -> str:
        if HAS_CHATTERBOX:
            return "chatterbox_native"
        if self._fallback is not None:
            return f"kokoro_explicit_fallback:{self._fallback.backend_name}"
        return "unavailable"

    async def synthesize_stream(
        self,
        text: str,
        start_word_idx: int = 0,
        start_offset_ms: float = 0.0,
    ) -> AsyncIterator[SynthesizedChunk]:
        if self._fallback is not None:
            async for chunk in self._fallback.synthesize_stream(
                text=text,
                start_word_idx=start_word_idx,
                start_offset_ms=start_offset_ms,
            ):
                yield chunk
            return
        raise RuntimeError("Native Chatterbox synthesis requires runtime model initialization")
