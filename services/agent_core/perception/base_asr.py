"""Abstract streaming ASR contract and LocalAgreement-k stabilization buffer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class TranscriptUpdate:
    committed_text: str
    hypothesis_text: str
    is_final: bool
    latency_ms: float

    @property
    def full_text(self) -> str:
        if self.committed_text and self.hypothesis_text:
            return f"{self.committed_text} {self.hypothesis_text}".strip()
        return (self.committed_text or self.hypothesis_text).strip()


class LocalAgreementBuffer:
    """Commits prefix tokens once `k` consecutive streaming hypotheses agree (LocalAgreement-2)."""

    def __init__(self, k: int = 2) -> None:
        self.k = max(2, k)
        self._history: deque[list[str]] = deque(maxlen=self.k)
        self._committed_words: list[str] = []

    def reset(self) -> None:
        self._history.clear()
        self._committed_words.clear()

    @property
    def committed_text(self) -> str:
        return " ".join(self._committed_words)

    def push_hypothesis(self, hypothesis: str, is_final: bool = False) -> TranscriptUpdate:
        words = [w for w in hypothesis.strip().split() if w]
        if is_final:
            if len(words) > len(self._committed_words):
                self._committed_words = words
            return TranscriptUpdate(
                committed_text=" ".join(self._committed_words),
                hypothesis_text="",
                is_final=True,
                latency_ms=0.0,
            )

        self._history.append(words)
        if len(self._history) >= self.k:
            common_len = self._longest_common_prefix_len(list(self._history))
            if common_len > len(self._committed_words):
                self._committed_words = words[:common_len]

        tail = words[len(self._committed_words) :] if len(words) >= len(self._committed_words) else []
        return TranscriptUpdate(
            committed_text=" ".join(self._committed_words),
            hypothesis_text=" ".join(tail),
            is_final=False,
            latency_ms=0.0,
        )

    @staticmethod
    def _longest_common_prefix_len(sequences: list[list[str]]) -> int:
        if not sequences:
            return 0
        min_len = min(len(seq) for seq in sequences)
        matched = 0
        for idx in range(min_len):
            token = sequences[0][idx].lower().strip(".,!?")
            if all(seq[idx].lower().strip(".,!?") == token for seq in sequences[1:]):
                matched += 1
            else:
                break
        return matched


class BaseStreamingASR(ABC):
    """Streaming ASR seam consuming 16 kHz PCM frames and emitting TranscriptUpdate objects."""

    @abstractmethod
    async def transcribe_chunk(self, pcm_s16le: bytes, is_final: bool = False) -> TranscriptUpdate:
        """Processes an audio chunk and returns stabilized committed + hypothesis text."""

    @abstractmethod
    def reset(self) -> None:
        """Resets streaming acoustic buffers and agreement state between turns."""
