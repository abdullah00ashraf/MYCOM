"""Semantic End-of-Turn (EOU) completeness scorer (ONNX optional + linguistic heuristics)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import onnxruntime as ort


_DANGLING_TAIL_WORDS = frozenset({
    "and",
    "but",
    "or",
    "so",
    "because",
    "if",
    "while",
    "when",
    "where",
    "for",
    "to",
    "of",
    "in",
    "on",
    "at",
    "with",
    "the",
    "a",
    "an",
    "my",
    "our",
    "your",
    "actually",
    "wait",
    "um",
    "uh",
    "er",
    "like",
    "let",
    "check",
    "checking",
})

_CONJUNCTION_PAUSE_MARKERS = ("...", "—", "--", ",")
_TERMINAL_PUNCT = (".", "?", "!")


class EOUClassifier:
    """Computes semantic End-of-Turn probability P_EOU(transcript) in [0, 1]."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self._session: ort.InferenceSession | None = None
        if model_path is not None:
            resolved = Path(model_path)
            if resolved.exists() and resolved.is_file():
                try:
                    self._session = ort.InferenceSession(
                        str(resolved),
                        providers=["CPUExecutionProvider"],
                    )
                except Exception:
                    self._session = None

    def score_utterance(
        self,
        transcript: str,
        silence_ms: float = 0.0,
    ) -> float:
        """Scores likelihood that `transcript` represents a semantically complete turn."""
        cleaned = transcript.strip()
        if not cleaned:
            return 0.0

        lower = cleaned.lower()
        tokens = re.findall(r"[a-z0-9']+", lower)
        if not tokens:
            return 0.0

        score = 0.50

        # Explicit dangling pause / hesitation markers suppress EOU
        if cleaned.endswith(_CONJUNCTION_PAUSE_MARKERS):
            score -= 0.28

        last_token = tokens[-1]
        if last_token in _DANGLING_TAIL_WORDS:
            score -= 0.32
        elif cleaned.endswith(_TERMINAL_PUNCT):
            score += 0.32

        # Interrogative or complete imperative clauses raise EOU
        first_token = tokens[0]
        if first_token in {"what", "why", "how", "when", "where", "who", "can", "could", "is", "are", "do", "does"}:
            if len(tokens) >= 4 and last_token not in _DANGLING_TAIL_WORDS:
                score += 0.16

        if len(tokens) >= 4 and last_token not in _DANGLING_TAIL_WORDS:
            score += 0.12

        if len(tokens) <= 2 and last_token in {"wait", "actually", "um", "uh", "well", "so"}:
            score -= 0.25

        # Gentle silence decay reinforcement after 350ms without continuation
        if silence_ms > 350.0 and last_token not in _DANGLING_TAIL_WORDS:
            silence_boost = min(0.14, (silence_ms - 350.0) / 2500.0)
            score += silence_boost

        return float(np.clip(score, 0.02, 0.98))
