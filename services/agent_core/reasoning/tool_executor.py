"""Interrupt-safe async tool executor bound to Intent DAG IDs."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

ToolFn = Callable[[dict[str, Any]], Awaitable[Any]]


@dataclass
class ToolExecutionRecord:
    intent_id: str
    tool_name: str
    status: str  # "running" | "completed" | "cancelled" | "failed"
    result: Any = None
    task: asyncio.Task[Any] | None = field(default=None, repr=False)


class ToolExecutor:
    """Runs async tools keyed by `intent_id` so SUPERSEDE / HARD_BARGE_IN aborts stale side effects."""

    def __init__(self) -> None:
        self._registry: dict[str, ToolFn] = {}
        self._active: dict[str, ToolExecutionRecord] = {}
        self._results: dict[str, Any] = {}
        self._register_builtin_diagnostics()

    def register_tool(self, name: str, fn: ToolFn) -> None:
        self._registry[name] = fn

    def get_result(self, intent_id: str) -> Any:
        return self._results.get(intent_id)

    def all_results(self) -> dict[str, Any]:
        return dict(self._results)

    def _register_builtin_diagnostics(self) -> None:
        async def check_logs(entities: dict[str, Any]) -> str:
            node = entities.get("target_node", "node_unknown")
            return f"{node} logs healthy (0 errors in last 15m)"

        async def get_memory_stats(entities: dict[str, Any]) -> str:
            node = entities.get("target_node", "node_unknown")
            return f"{node} RAM 64% used (11.4 GB free)"

        async def deploy(entities: dict[str, Any]) -> str:
            env = entities.get("environment", "staging")
            return f"deployment queued for {env}"

        async def notify_channel(entities: dict[str, Any]) -> str:
            channel = entities.get("channel", "ops")
            return f"notification dispatched to #{channel}"

        self.register_tool("check_logs", check_logs)
        self.register_tool("get_memory_stats", get_memory_stats)
        self.register_tool("deploy", deploy)
        self.register_tool("notify_channel", notify_channel)

    async def launch_for_intent(
        self,
        intent_id: str,
        tool_name: str,
        entities: dict[str, Any],
    ) -> ToolExecutionRecord:
        if tool_name not in self._registry:
            rec = ToolExecutionRecord(
                intent_id=intent_id,
                tool_name=tool_name,
                status="failed",
                result=f"Unknown tool: {tool_name}",
            )
            return rec

        await self.cancel_intent_tool(intent_id)
        fn = self._registry[tool_name]
        rec = ToolExecutionRecord(intent_id=intent_id, tool_name=tool_name, status="running")

        async def _runner() -> Any:
            try:
                out = await fn(entities)
                rec.status = "completed"
                rec.result = out
                self._results[intent_id] = out
                return out
            except asyncio.CancelledError:
                rec.status = "cancelled"
                raise
            except Exception as exc:
                rec.status = "failed"
                rec.result = str(exc)
                logger.warning("tool_execution_failed", intent_id=intent_id, tool=tool_name, error=str(exc))
                return None

        rec.task = asyncio.create_task(_runner(), name=f"tool-{intent_id}-{tool_name}")
        self._active[intent_id] = rec
        return rec

    async def cancel_intent_tool(self, intent_id: str) -> bool:
        rec = self._active.pop(intent_id, None)
        self._results.pop(intent_id, None)
        if rec is None or rec.task is None:
            return False
        if not rec.task.done():
            rec.task.cancel()
            try:
                await rec.task
            except asyncio.CancelledError:
                pass
        rec.status = "cancelled"
        return True

    async def cancel_all(self) -> int:
        ids = list(self._active.keys())
        cancelled = 0
        for iid in ids:
            if await self.cancel_intent_tool(iid):
                cancelled += 1
        return cancelled
