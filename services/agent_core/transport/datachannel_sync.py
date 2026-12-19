"""Bidirectional JSON telemetry broadcaster over WebRTC DataChannel / WebSocket."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import structlog
from pydantic import BaseModel

from services.agent_core.event_bus import EventBus, Plane

logger = structlog.get_logger(__name__)

SenderCallback = Callable[[str], Awaitable[None]]


class DataChannelSync:
    """Bridges internal EventBus telemetry updates to connected WebRTC/WS clients."""

    TELEMETRY_TOPICS = (
        "telemetry.arbitration",
        "telemetry.dual_horizon",
        "telemetry.intent_dag",
        "telemetry.latency",
        "telemetry.audio_out",
        "control.barge_in_flush",
        "control.confirmation_required",
        "control.ice_state",
    )

    def __init__(self, event_bus: EventBus) -> None:
        self._bus = event_bus
        self._sinks: dict[str, SenderCallback] = {}
        self._unsubscribers: list[Callable[[], None]] = []
        self._history: list[str] = []
        self._max_history = 100

    def attach(self) -> None:
        if self._unsubscribers:
            return
        for topic in self.TELEMETRY_TOPICS:
            self._unsubscribers.append(self._bus.subscribe(topic, self._on_event))

    def detach(self) -> None:
        for unsub in self._unsubscribers:
            unsub()
        self._unsubscribers.clear()

    def register_sink(self, client_id: str, sender: SenderCallback) -> None:
        self._sinks[client_id] = sender

    def unregister_sink(self, client_id: str) -> None:
        self._sinks.pop(client_id, None)

    @property
    def recent_payloads(self) -> list[str]:
        return list(self._history)

    async def broadcast_model(self, model: BaseModel) -> None:
        await self._broadcast_json(model.model_dump_json())

    async def _on_event(self, payload: Any) -> None:
        if isinstance(payload, BaseModel):
            raw_json = payload.model_dump_json()
        elif isinstance(payload, dict):
            import json

            raw_json = json.dumps(payload)
        elif isinstance(payload, str):
            raw_json = payload
        else:
            return
        await self._broadcast_json(raw_json)

    async def _broadcast_json(self, raw_json: str) -> None:
        self._history.append(raw_json)
        if len(self._history) > self._max_history:
            self._history.pop(0)

        if not self._sinks:
            return

        stale_clients: list[str] = []
        tasks: list[tuple[str, Awaitable[None]]] = []
        for client_id, sender in list(self._sinks.items()):
            tasks.append((client_id, sender(raw_json)))

        results = await asyncio.gather(*(t[1] for t in tasks), return_exceptions=True)
        for (client_id, _), res in zip(tasks, results):
            if isinstance(res, Exception):
                logger.warning("datachannel_send_failed", client_id=client_id, error=str(res))
                stale_clients.append(client_id)

        for client_id in stale_clients:
            self._sinks.pop(client_id, None)
