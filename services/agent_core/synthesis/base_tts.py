"""Abstract word-aligned streaming TTS contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass

from services.agent_core.schemas import SpeculativeToken


@dataclass(frozen=True)
class SynthesizedChunk:
    pcm_s16le: bytes
    sample_rate_hz: int
    word_alignments: list[SpeculativeToken]
    ttfb_ms: float
    is_final: bool = False


class BaseStreamingTTS(ABC):
    """Streaming TTS seam emitting 24 kHz PCM chunks paired with word timestamps."""

    @abstractmethod
    async def synthesize_stream(
        self,
        text: str,
        start_word_idx: int = 0,
        start_offset_ms: float = 0.0,
    ) -> AsyncIterator[SynthesizedChunk]:
        """Yields SynthesizedChunk items with accurate `[start_ms, end_ms]` word boundaries."""
