"""Cancellable proactive watchdogs for TTS TTFT latency masking and caller silence re-engagement."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


class ProactiveTimers:
    """Manages non-stacking single-shot latency masking and silence re-engagement watchdogs."""

    def __init__(
        self,
        ttft_cue_delay_sec: float = 0.45,
        silence_checkin_sec: float = 10.0,
        silence_wrapup_sec: float = 25.0,
    ) -> None:
        self.ttft_cue_delay_sec = max(0.02, ttft_cue_delay_sec)
        self.silence_checkin_sec = max(0.05, silence_checkin_sec)
        self.silence_wrapup_sec = max(self.silence_checkin_sec + 0.05, silence_wrapup_sec)
        self._ttft_task: asyncio.Task[None] | None = None
        self._silence_task: asyncio.Task[None] | None = None
        self._ttft_fired_turn: str | None = None

    def start_ttft_watchdog(
        self,
        turn_id: str,
        on_delay: Callable[[], Awaitable[Any]],
    ) -> None:
        """Emits at most one thinking cue per turn if LLM TTFT exceeds `ttft_cue_delay_sec`."""
        self.cancel_ttft_watchdog()
        if self._ttft_fired_turn == turn_id:
            return

        async def _runner() -> None:
            try:
                await asyncio.sleep(self.ttft_cue_delay_sec)
                self._ttft_fired_turn = turn_id
                await on_delay()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("ttft_watchdog_callback_error", error=str(exc))

        self._ttft_task = asyncio.create_task(_runner(), name=f"ttft-cue-{turn_id}")

    def cancel_ttft_watchdog(self) -> None:
        if self._ttft_task is not None and not self._ttft_task.done():
            self._ttft_task.cancel()
        self._ttft_task = None

    def start_silence_watchdog(
        self,
        can_prompt: Callable[[], bool],
        on_checkin: Callable[[], Awaitable[Any]],
        on_wrapup: Callable[[], Awaitable[Any]],
    ) -> None:
        """Starts/resets the 10s check-in and 25s wrap-up silence watchdog."""
        self.cancel_silence_watchdog()

        async def _runner() -> None:
            try:
                await asyncio.sleep(self.silence_checkin_sec)
                if can_prompt():
                    await on_checkin()
                remaining = max(0.02, self.silence_wrapup_sec - self.silence_checkin_sec)
                await asyncio.sleep(remaining)
                if can_prompt():
                    await on_wrapup()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("silence_watchdog_callback_error", error=str(exc))

        self._silence_task = asyncio.create_task(_runner(), name="silence-watchdog")

    def cancel_silence_watchdog(self) -> None:
        if self._silence_task is not None and not self._silence_task.done():
            self._silence_task.cancel()
        self._silence_task = None

    async def cancel_all(self) -> None:
        """Cancels and awaits all active watchdogs cleanly (must run in session.close())."""
        tasks: list[asyncio.Task[None]] = []
        for t in (self._ttft_task, self._silence_task):
            if t is not None and not t.done():
                t.cancel()
                tasks.append(t)
        self._ttft_task = None
        self._silence_task = None
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
