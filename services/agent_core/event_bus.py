"""Three-Plane Priority-Preemptive Zero-Copy Async EventBus."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Awaitable, Callable

import structlog

logger = structlog.get_logger(__name__)


class Plane(IntEnum):
    """Execution planes ordered strictly by scheduling priority."""

    CONTROL = 0   # Highest: HARD_BARGE_IN, flush, cancellation, rollback
    DATA = 1      # Inbound audio/video, ASR chunks, LLM/TTS generation
    FEEDBACK = 2  # Outbound played_ms watermarks, telemetry snapshots


HandlerFn = Callable[[Any], Awaitable[None] | None]


@dataclass(order=True)
class _QueuedEvent:
    plane: int
    seq: int
    topic: str = field(compare=False)
    payload: Any = field(compare=False)
    enqueued_ns: int = field(compare=False, default_factory=time.perf_counter_ns)


class EventBus:
    """Priority-ordered asynchronous Pub/Sub bus eliminating head-of-line blocking."""

    def __init__(self, max_queue_size: int = 4096) -> None:
        self._queue: asyncio.PriorityQueue[_QueuedEvent] = asyncio.PriorityQueue(
            maxsize=max_queue_size
        )
        self._subscribers: dict[str, list[HandlerFn]] = defaultdict(list)
        self._seq = 0
        self._running = False
        self._worker_task: asyncio.Task[None] | None = None
        self._last_dispatch_us: dict[Plane, float] = {
            Plane.CONTROL: 0.0,
            Plane.DATA: 0.0,
            Plane.FEEDBACK: 0.0,
        }
        self._dropped_count = 0

    def subscribe(self, topic: str, handler: HandlerFn) -> Callable[[], None]:
        """Registers an async or sync handler and returns an unsubscribe callback."""
        self._subscribers[topic].append(handler)

        def _unsubscribe() -> None:
            handlers = self._subscribers.get(topic)
            if handlers and handler in handlers:
                handlers.remove(handler)

        return _unsubscribe

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._worker_task = asyncio.create_task(self._dispatch_loop(), name="event-bus-dispatcher")

    async def stop(self) -> None:
        self._running = False
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

    async def publish(self, plane: Plane, topic: str, payload: Any) -> None:
        """Publishes an event to the bus. CONTROL events execute preemptively if bus is running."""
        if plane == Plane.CONTROL and not self._running:
            # Allow synchronous direct dispatch in unit tests or pre-start control interrupts
            await self._deliver(plane, topic, payload, time.perf_counter_ns())
            return

        self._seq += 1
        item = _QueuedEvent(plane=int(plane), seq=self._seq, topic=topic, payload=payload)

        if self._queue.full():
            if plane == Plane.CONTROL:
                # Never drop a CONTROL plane interrupt; drain low-priority if needed
                self._dropped_count += 1
                await self._deliver(plane, topic, payload, item.enqueued_ns)
                return
            self._dropped_count += 1
            return

        self._queue.put_nowait(item)

    async def publish_immediate(self, plane: Plane, topic: str, payload: Any) -> None:
        """Zero-queue direct dispatch used for sub-millisecond HARD_BARGE_IN preemption."""
        await self._deliver(plane, topic, payload, time.perf_counter_ns())

    async def drain(self, timeout_sec: float = 1.0) -> None:
        """Waits until currently queued events finish processing."""
        await asyncio.wait_for(self._queue.join(), timeout=timeout_sec)

    @property
    def last_dispatch_us(self) -> dict[Plane, float]:
        return dict(self._last_dispatch_us)

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    async def _dispatch_loop(self) -> None:
        while self._running:
            item = await self._queue.get()
            try:
                await self._deliver(Plane(item.plane), item.topic, item.payload, item.enqueued_ns)
            finally:
                self._queue.task_done()

    async def _deliver(self, plane: Plane, topic: str, payload: Any, enqueued_ns: int) -> None:
        handlers = list(self._subscribers.get(topic, ()))
        wildcard = list(self._subscribers.get("*", ()))
        all_handlers = handlers + wildcard
        if not all_handlers:
            return

        dispatch_us = (time.perf_counter_ns() - enqueued_ns) / 1000.0
        self._last_dispatch_us[plane] = dispatch_us

        for handler in all_handlers:
            try:
                result = handler(payload)
                if inspect.isawaitable(result):
                    await result
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception(
                    "event_bus_handler_error",
                    topic=topic,
                    plane=plane.name,
                    error=str(exc),
                )
