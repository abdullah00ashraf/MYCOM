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

        # Gentle silence decay reinforcement up to 850ms preserves mid-turn pauses,
        # then ramps cleanly so unpunctuated complete phrases still trigger END_OF_TURN.
        if silence_ms > 350.0:
            if last_token not in _DANGLING_TAIL_WORDS and not cleaned.endswith(_CONJUNCTION_PAUSE_MARKERS):
                if silence_ms <= 850.0:
                    silence_boost = min(0.14, (silence_ms - 350.0) / 2500.0)
                else:
                    silence_boost = min(0.46, 0.14 + ((silence_ms - 850.0) / 500.0) * 0.32)
                score += silence_boost
            elif silence_ms >= 2200.0:
                score += min(0.65, 0.35 + (silence_ms - 2200.0) / 1000.0)

        heuristic_prob = float(np.clip(score, 0.02, 0.98))

        if self._session is not None:
            onnx_prob = self._infer_onnx_eou(cleaned, tokens, silence_ms)
            if onnx_prob is not None:
                return float(np.clip(0.65 * onnx_prob + 0.35 * heuristic_prob, 0.02, 0.98))

        return heuristic_prob

    def _infer_onnx_eou(self, cleaned: str, tokens: list[str], silence_ms: float) -> float | None:
        assert self._session is not None
        try:
            inp_meta = self._session.get_inputs()[0]
            feat_vec = np.array(
                [
                    1.0 if cleaned.endswith(_TERMINAL_PUNCT) else 0.0,
                    1.0 if cleaned.endswith(_CONJUNCTION_PAUSE_MARKERS) else 0.0,
                    1.0 if tokens[-1] in _DANGLING_TAIL_WORDS else 0.0,
                    min(1.0, len(tokens) / 12.0),
                    min(1.0, silence_ms / 1000.0),
                    1.0 if tokens[0] in {"what", "why", "how", "when", "where", "who", "can", "is", "are"} else 0.0,
                    1.0 if tokens[-1] in {"wait", "actually", "um", "uh", "well", "so"} else 0.0,
                    min(1.0, len(cleaned) / 80.0),
                ],
                dtype=np.float32,
            )
            target_dim = inp_meta.shape[-1] if isinstance(inp_meta.shape[-1], int) else feat_vec.size
            if target_dim > feat_vec.size:
                padded = np.zeros(target_dim, dtype=np.float32)
                padded[: feat_vec.size] = feat_vec
                feat_vec = padded
            else:
                feat_vec = feat_vec[:target_dim]

            outputs = self._session.run(None, {inp_meta.name: feat_vec.reshape(1, -1)})
            raw = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
            if raw.size == 1:
                val = float(raw[0])
                if 0.0 <= val <= 1.0:
                    return val
                return float(1.0 / (1.0 + np.exp(-np.clip(val, -20.0, 20.0))))
            exp_vals = np.exp(raw - np.max(raw))
            probs = exp_vals / np.sum(exp_vals)
            return float(probs[-1])
        except Exception:
            return None
