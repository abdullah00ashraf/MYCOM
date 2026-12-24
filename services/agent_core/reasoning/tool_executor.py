"""Interrupt-safe async tool executor bound to Intent DAG IDs with real system & audit backends."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any
from urllib.request import Request, urlopen

import psutil
import structlog

from services.agent_core.security import redact_entities, redact_pii

logger = structlog.get_logger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[3]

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

    def __init__(self, workspace_root: Path | None = None) -> None:
        self.workspace_root = Path(workspace_root) if workspace_root is not None else PROJECT_ROOT
        self.receipts_dir = self.workspace_root / "audit_artifacts" / "deploy_receipts"
        self.notifications_path = self.workspace_root / "audit_artifacts" / "notifications.jsonl"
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

    def _collect_recent_log_files(self) -> list[Path]:
        candidates: list[Path] = []
        for sub in (self.workspace_root / "logs", self.workspace_root / "audit_artifacts"):
            if sub.exists():
                for ext in ("*.log", "*.jsonl"):
                    candidates.extend(sub.rglob(ext))
        candidates = [p for p in candidates if p.is_file() and p != self.notifications_path]
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[:4]

    def _register_builtin_diagnostics(self) -> None:
        async def check_logs(entities: dict[str, Any]) -> str:
            node = redact_pii(str(entities.get("target_node", "local_host")))
            files = self._collect_recent_log_files()
            error_hits = 0
            line_count = 0
            for log_path in files:
                try:
                    raw = log_path.read_text(encoding="utf-8", errors="replace")[-8192:]
                except OSError:
                    continue
                tail_lines = raw.splitlines()[-40:]
                line_count += len(tail_lines)
                for line in tail_lines:
                    clean = redact_pii(line).lower()
                    if any(tok in clean for tok in ("traceback", "[error]", "critical", "fatal", "exception")):
                        error_hits += 1
            return (
                f"{node} logs scanned ({len(files)} file(s), "
                f"{error_hits} errors across {line_count} recent lines)"
            )

        async def get_memory_stats(entities: dict[str, Any]) -> str:
            node = redact_pii(str(entities.get("target_node", "local_host")))
            vm = psutil.virtual_memory()
            avail_gb = vm.available / (1024.0 ** 3)
            rss_mb = psutil.Process().memory_info().rss / (1024.0 ** 2)
            cpu_pct = psutil.cpu_percent(interval=None)
            return (
                f"{node} RAM {vm.percent:.0f}% used "
                f"({avail_gb:.2f} GB free, proc RSS {rss_mb:.0f} MB, CPU {cpu_pct:.0f}%)"
            )

        async def deploy(entities: dict[str, Any]) -> str:
            safe_entities = redact_entities(entities)
            env = str(safe_entities.get("environment", "staging"))
            self.receipts_dir.mkdir(parents=True, exist_ok=True)
            ts_ns = time.time_ns()
            receipt_body = {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "environment": env,
                "target_node": safe_entities.get("target_node"),
                "entities": safe_entities,
                "status": "queued_with_audit_receipt",
            }
            canonical = json.dumps(receipt_body, sort_keys=True)
            digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
            receipt_body["sha256_prefix"] = digest
            receipt_path = self.receipts_dir / f"deploy_{ts_ns}_{digest}.json"
            receipt_path.write_text(json.dumps(receipt_body, indent=2), encoding="utf-8")
            return f"deployment queued for {env} (receipt={receipt_path.name})"

        async def notify_channel(entities: dict[str, Any]) -> str:
            safe_entities = redact_entities(entities)
            channel = str(safe_entities.get("channel", "ops"))
            message = redact_pii(str(safe_entities.get("message", safe_entities.get("utterance", "agent notification"))))
            record = {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "channel": channel,
                "message": message,
                "entities": safe_entities,
            }
            self.notifications_path.parent.mkdir(parents=True, exist_ok=True)
            with self.notifications_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

            webhook_url = os.getenv("MYCOM_NOTIFY_WEBHOOK_URL", "").strip()
            webhook_note = ""
            if webhook_url.startswith(("http://", "https://")):
                try:
                    req = Request(
                        webhook_url,
                        data=json.dumps(record).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlopen(req, timeout=2.0):  # noqa: S310
                        webhook_note = "+webhook"
                except Exception as exc:
                    logger.warning("notify_webhook_failed", error=str(exc))
                    webhook_note = "+webhook_failed"

            return f"notification dispatched to #{channel} (spool={self.notifications_path.name}{webhook_note})"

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
