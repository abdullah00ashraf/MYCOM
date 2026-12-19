"""Playback Alignment Tracker mapping WebRTC played_ms / client ACK to spoken word index."""

from __future__ import annotations

from services.agent_core.event_bus import EventBus, Plane
from services.agent_core.memory.dual_horizon_store import DualHorizonStore
from services.agent_core.schemas import DualHorizonState, SpeculativeToken


class AlignmentTracker:
    """Tracks outbound playback progress from client WebRTC ACKs or server ring-buffer pops."""

    def __init__(
        self,
        store: DualHorizonStore,
        event_bus: EventBus | None = None,
        commit_ratio: float = 0.5,
    ) -> None:
        self.store = store
        self._bus = event_bus
        self.commit_ratio = commit_ratio
        self._client_ack_ms: float | None = None

    @property
    def has_client_ack(self) -> bool:
        return self._client_ack_ms is not None

    @property
    def latest_client_ack_ms(self) -> float | None:
        return self._client_ack_ms

    def reset_turn(self) -> None:
        self._client_ack_ms = None

    def resolve_spoken_word_index(
        self,
        tokens: list[SpeculativeToken],
        played_ms: float,
    ) -> int:
        """Returns the highest 0-based index of tokens satisfying the 50% midpoint rule (-1 if none)."""
        max_idx = -1
        for i, tok in enumerate(tokens):
            midpoint = tok.start_ms + self.commit_ratio * (tok.end_ms - tok.start_ms)
            if midpoint <= played_ms:
                max_idx = i
        return max_idx

    async def on_client_playback_ack(self, played_ms: float) -> DualHorizonState:
        """Records authoritative WebRTC/AudioWorklet playback watermark from the remote client."""
        clamped = max(0.0, played_ms)
        self._client_ack_ms = clamped if self._client_ack_ms is None else max(self._client_ack_ms, clamped)
        state = self.store.advance_playback(self._client_ack_ms)
        if self._bus is not None:
            await self._bus.publish(Plane.FEEDBACK, "telemetry.dual_horizon", state)
        return state

    async def update_played_ms(self, played_ms: float) -> DualHorizonState:
        """Advances playback watermark on DualHorizonStore unless a client ACK leads it."""
        effective = played_ms if self._client_ack_ms is None else max(self._client_ack_ms, played_ms * 0.0)
        if self._client_ack_ms is not None:
            return self.store.snapshot()
        state = self.store.advance_playback(effective)
        if self._bus is not None:
            await self._bus.publish(Plane.FEEDBACK, "telemetry.dual_horizon", state)
        return state
