"""Smooth prosodic recovery generator after false-alarm interruptions (6s TTL cache)."""

from __future__ import annotations

import re

from services.agent_core.memory.dual_horizon_store import DualHorizonStore


_RESUME_PHRASES = (
    "go ahead",
    "keep going",
    "continue",
    "sorry",
    "my bad",
    "please continue",
    "carry on",
    "as you were",
)


class ProsodicRecoveryEngine:
    """Detects caller yield cues and seamlessly resumes discarded Draft tokens from word i_max+1."""

    @staticmethod
    def is_resume_request(utterance: str) -> bool:
        cleaned = re.sub(r"[^a-z0-9\s]", "", utterance.lower()).strip()
        if not cleaned:
            return False
        # Avoid false triggers if caller immediately issues a new command after apologizing
        if any(neg in cleaned for neg in ("actually", "instead", "stop", "check ", "deploy ")):
            return False
        return any(phrase in cleaned for phrase in _RESUME_PHRASES)

    def attempt_recovery(
        self,
        store: DualHorizonStore,
        utterance: str,
        now_monotonic: float | None = None,
    ) -> str | None:
        """Returns smoothed continuation text from word i_max+1 if recovery_cache is valid."""
        if not self.is_resume_request(utterance):
            return None
        tokens = store.pop_recovery_if_valid(now_monotonic=now_monotonic)
        if not tokens:
            return None
        remainder = " ".join(tok.word for tok in tokens).strip()
        if not remainder:
            return None
        return f"Sure, continuing: {remainder}"
