"""Word-timestamp alignment and exact context rollback engine (Section 5.2)."""

from __future__ import annotations

from services.agent_core.event_bus import EventBus, Plane
from services.agent_core.memory.dual_horizon_store import DualHorizonStore
from services.agent_core.schemas import DualHorizonState


class RollbackEngine:
    """Executes transactional Dual-Horizon truncation on HARD_BARGE_IN."""

    def __init__(
        self,
        store: DualHorizonStore,
        event_bus: EventBus | None = None,
        jitter_compensation_ms: float = 45.0,
    ) -> None:
        self.store = store
        self._bus = event_bus
        self.jitter_compensation_ms = max(0.0, jitter_compensation_ms)

    def compute_effective_heard_ms(
        self,
        interrupt_time_ms: float,
        turn_start_ms: float,
        jitter_override_ms: float | None = None,
    ) -> float:
        """Computes T_played = max(0, T_int - T_turn_start - Delta_jitter)."""
        delta_jitter = (
            self.jitter_compensation_ms if jitter_override_ms is None else max(0.0, jitter_override_ms)
        )
        return max(0.0, (interrupt_time_ms - turn_start_ms) - delta_jitter)

    async def rollback_on_interrupt(
        self,
        played_audio_ms: float | None = None,
        interrupt_time_ms: float | None = None,
        turn_start_ms: float | None = None,
        apply_jitter_compensation: bool = True,
        now_monotonic: float | None = None,
    ) -> DualHorizonState:
        """Rolls back unspoken words using exact playback watermark and emits telemetry."""
        if played_audio_ms is not None:
            effective_ms = (
                max(0.0, played_audio_ms - self.jitter_compensation_ms)
                if apply_jitter_compensation
                else max(0.0, played_audio_ms)
            )
        elif interrupt_time_ms is not None and turn_start_ms is not None:
            effective_ms = self.compute_effective_heard_ms(interrupt_time_ms, turn_start_ms)
        else:
            effective_ms = self.store.snapshot().played_audio_ms

        state = self.store.apply_rollback(
            effective_heard_ms=effective_ms,
            now_monotonic=now_monotonic,
        )
        if self._bus is not None:
            await self._bus.publish_immediate(Plane.CONTROL, "telemetry.dual_horizon", state)
        return state
