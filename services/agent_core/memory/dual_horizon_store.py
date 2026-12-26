"""Dual-Horizon Memory Store managing Committed History, Speculative Buffer, and Recovery Cache."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from services.agent_core.schemas import DualHorizonState, GenerationState, SpeculativeToken
from services.agent_core.security import redact_pii


@dataclass(frozen=True)
class CommittedTurn:
    turn_id: str
    role: str  # "user" | "assistant" | "system"
    text: str
    timestamp_ms: int
    interrupted: bool = False


@dataclass
class RecoveryEntry:
    turn_id: str
    tokens: list[SpeculativeToken]
    expires_at_monotonic: float


class DualHorizonStore:
    """Separates confirmed Committed History from unplayed Speculative Buffer tokens."""

    def __init__(
        self,
        recovery_ttl_sec: float = 6.0,
        commit_ratio: float = 0.5,
        max_committed_turns: int = 200,
    ) -> None:
        self.recovery_ttl_sec = max(0.5, recovery_ttl_sec)
        self.commit_ratio = max(0.0, min(1.0, commit_ratio))
        self.max_committed_turns = max_committed_turns

        self._committed_history: list[CommittedTurn] = []
        self._active_turn_id: str | None = None
        self._generation_state: GenerationState = GenerationState.IDLE
        self._speculative_tokens: list[SpeculativeToken] = []
        self._played_audio_ms: float = 0.0
        self._recovery_cache: RecoveryEntry | None = None
        self._last_rolled_back_words: list[str] = []
        self._last_dropped_suffix: str = ""
        self._last_committed_after_rollback: str = ""

    @property
    def last_dropped_suffix(self) -> str:
        """Last discarded unspoken suffix stored separately from committed history."""
        return self._last_dropped_suffix

    @property
    def committed_history(self) -> list[CommittedTurn]:
        return list(self._committed_history)

    @property
    def active_turn_id(self) -> str | None:
        return self._active_turn_id

    def add_user_turn(self, turn_id: str, text: str, timestamp_ms: int | None = None) -> None:
        cleaned = redact_pii(text.strip())
        if not cleaned:
            return
        ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
        self._append_committed(CommittedTurn(turn_id=turn_id, role="user", text=cleaned, timestamp_ms=ts))

    def begin_assistant_turn(self, turn_id: str) -> None:
        self._active_turn_id = turn_id
        self._generation_state = GenerationState.STREAMING
        self._speculative_tokens = []
        self._played_audio_ms = 0.0
        self._last_rolled_back_words = []
        self._last_dropped_suffix = ""
        self._last_committed_after_rollback = ""

    def append_speculative_tokens(self, tokens: list[SpeculativeToken]) -> None:
        if not tokens:
            return
        self._speculative_tokens.extend(tokens)

    def advance_playback(self, played_ms: float) -> DualHorizonState:
        """Promotes speculative tokens whose >=50% midpoint elapsed before `played_ms`."""
        self._played_audio_ms = max(self._played_audio_ms, max(0.0, played_ms))
        for idx, tok in enumerate(self._speculative_tokens):
            midpoint = tok.start_ms + self.commit_ratio * (tok.end_ms - tok.start_ms)
            if midpoint <= self._played_audio_ms:
                if not tok.committed:
                    self._speculative_tokens[idx] = tok.model_copy(update={"committed": True})
        return self.snapshot()

    def apply_rollback(
        self,
        effective_heard_ms: float,
        interrupt_marker: str = "[INTERRUPTED_BY_USER]",
        now_monotonic: float | None = None,
        timestamp_ms: int | None = None,
    ) -> DualHorizonState:
        """Commits words heard before `effective_heard_ms`, discards tail, and caches recovery suffix."""
        now_mono = now_monotonic if now_monotonic is not None else time.monotonic()
        ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
        turn_id = self._active_turn_id or "turn_unknown"
        self._played_audio_ms = max(0.0, effective_heard_ms)

        heard_tokens: list[SpeculativeToken] = []
        discarded_tokens: list[SpeculativeToken] = []

        # Keep monotonic prefix up to the last word satisfying the 50% playback rule
        max_heard_idx = -1
        for i, tok in enumerate(self._speculative_tokens):
            midpoint = tok.start_ms + self.commit_ratio * (tok.end_ms - tok.start_ms)
            if midpoint <= self._played_audio_ms:
                max_heard_idx = i

        for i, tok in enumerate(self._speculative_tokens):
            if i <= max_heard_idx:
                heard_tokens.append(tok.model_copy(update={"committed": True}))
            else:
                discarded_tokens.append(tok.model_copy(update={"committed": False}))

        self._speculative_tokens = heard_tokens + discarded_tokens
        heard_text = " ".join(tok.word for tok in heard_tokens).strip()
        committed_line = f"{heard_text} {interrupt_marker}".strip() if heard_text else interrupt_marker

        self._append_committed(
            CommittedTurn(
                turn_id=turn_id,
                role="assistant",
                text=committed_line,
                timestamp_ms=ts,
                interrupted=True,
            )
        )

        self._generation_state = GenerationState.INTERRUPTED
        self._last_rolled_back_words = [tok.word for tok in discarded_tokens]
        self._last_dropped_suffix = " ".join(tok.word for tok in discarded_tokens).strip()
        self._last_committed_after_rollback = committed_line

        if discarded_tokens:
            self._recovery_cache = RecoveryEntry(
                turn_id=turn_id,
                tokens=discarded_tokens,
                expires_at_monotonic=now_mono + self.recovery_ttl_sec,
            )
        else:
            self._recovery_cache = None

        return self.snapshot(now_monotonic=now_mono)

    def finalize_turn(self, timestamp_ms: int | None = None) -> DualHorizonState:
        """Commits all remaining speculative tokens at normal end of assistant speech."""
        ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
        turn_id = self._active_turn_id or "turn_unknown"
        committed = [tok.model_copy(update={"committed": True}) for tok in self._speculative_tokens]
        self._speculative_tokens = committed
        full_text = " ".join(tok.word for tok in committed).strip()
        if full_text:
            self._append_committed(
                CommittedTurn(
                    turn_id=turn_id,
                    role="assistant",
                    text=full_text,
                    timestamp_ms=ts,
                    interrupted=False,
                )
            )
        self._generation_state = GenerationState.COMPLETED
        self._last_committed_after_rollback = full_text
        self._last_rolled_back_words = []
        self._last_dropped_suffix = ""
        return self.snapshot()

    def replace_last_assistant_display(self, turn_id: str, display_text: str) -> None:
        """Updates a completed (non-interrupted) assistant turn in history with rich text/code."""
        cleaned = redact_pii(display_text.strip())
        if not cleaned:
            return
        for idx in range(len(self._committed_history) - 1, -1, -1):
            item = self._committed_history[idx]
            if item.turn_id == turn_id and item.role == "assistant" and not item.interrupted:
                self._committed_history[idx] = CommittedTurn(
                    turn_id=item.turn_id,
                    role=item.role,
                    text=cleaned,
                    timestamp_ms=item.timestamp_ms,
                    interrupted=False,
                )
                self._last_committed_after_rollback = cleaned
                return

    def pop_recovery_if_valid(self, now_monotonic: float | None = None) -> list[SpeculativeToken]:
        """Returns discarded suffix tokens if within the 6-second TTL, otherwise clears cache."""
        if self._recovery_cache is None:
            return []
        now_mono = now_monotonic if now_monotonic is not None else time.monotonic()
        entry = self._recovery_cache
        self._recovery_cache = None
        if now_mono <= entry.expires_at_monotonic:
            return list(entry.tokens)
        return []

    def has_valid_recovery(self, now_monotonic: float | None = None) -> bool:
        if self._recovery_cache is None:
            return False
        now_mono = now_monotonic if now_monotonic is not None else time.monotonic()
        if now_mono > self._recovery_cache.expires_at_monotonic:
            self._recovery_cache = None
            return False
        return len(self._recovery_cache.tokens) > 0

    def to_llm_messages(self) -> list[dict[str, str]]:
        return [{"role": item.role, "content": item.text} for item in self._committed_history]

    def snapshot(self, now_monotonic: float | None = None) -> DualHorizonState:
        return DualHorizonState(
            turn_id=self._active_turn_id or "turn_idle",
            generation_state=self._generation_state,
            played_audio_ms=round(self._played_audio_ms, 2),
            speculative_tokens=list(self._speculative_tokens),
            committed_transcript_after_rollback=self._last_committed_after_rollback,
            rolled_back_words=list(self._last_rolled_back_words),
            recovery_available=self.has_valid_recovery(now_monotonic=now_monotonic),
        )

    def _append_committed(self, item: CommittedTurn) -> None:
        self._committed_history.append(item)
        if len(self._committed_history) > self.max_committed_turns:
            self._committed_history.pop(0)
