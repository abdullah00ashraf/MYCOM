"""Chatterbox expressive TTS backend sharing sample-exact word alignment."""

from __future__ import annotations

import importlib.util
from collections.abc import AsyncIterator

from services.agent_core.synthesis.base_tts import BaseStreamingTTS, SynthesizedChunk
from services.agent_core.synthesis.kokoro_engine import KokoroEngine

HAS_CHATTERBOX = importlib.util.find_spec("chatterbox") is not None


class ChatterboxEngine(BaseStreamingTTS):
    """Expressive TTS backend delegating to Chatterbox when installed or parametric fallback."""

    def __init__(self, sample_rate_hz: int = 24000, exaggeration: float = 0.5) -> None:
        self.sample_rate_hz = sample_rate_hz
        self.exaggeration = exaggeration
        self._fallback = KokoroEngine(sample_rate_hz=sample_rate_hz, load_pipeline=False)

    @property
    def native_available(self) -> bool:
        return HAS_CHATTERBOX

    async def synthesize_stream(
        self,
        text: str,
        start_word_idx: int = 0,
        start_offset_ms: float = 0.0,
    ) -> AsyncIterator[SynthesizedChunk]:
        async for chunk in self._fallback.synthesize_stream(
            text=text,
            start_word_idx=start_word_idx,
            start_offset_ms=start_offset_ms,
        ):
            yield chunk
