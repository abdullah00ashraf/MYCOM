"""Playback Alignment Tracker mapping WebRTC played_ms to exact spoken word index."""

from __future__ import annotations

from services.agent_core.event_bus import EventBus, Plane
from services.agent_core.memory.dual_horizon_store import DualHorizonStore
from services.agent_core.schemas import DualHorizonState, SpeculativeToken


class AlignmentTracker:
    """Tracks continuous outbound playback progress and promotes committed words."""

    def __init__(
        self,
        store: DualHorizonStore,
        event_bus: EventBus | None = None,
        commit_ratio: float = 0.5,
    ) -> None:
        self.store = store
        self._bus = event_bus
        self.commit_ratio = commit_ratio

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

    async def update_played_ms(self, played_ms: float) -> DualHorizonState:
        """Advances playback watermark on DualHorizonStore and emits FEEDBACK telemetry."""
        state = self.store.advance_playback(played_ms)
        if self._bus is not None:
            await self._bus.publish(Plane.FEEDBACK, "telemetry.dual_horizon", state)
        return state
