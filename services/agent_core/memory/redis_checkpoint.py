"""Async Redis persistence for EpisodicIntentDAG and latency telemetry snapshots."""

from __future__ import annotations

import json
from typing import Any

import redis.asyncio as aioredis
import structlog

from services.agent_core.schemas import EpisodicIntentDAG, LatencyTelemetry
from services.agent_core.security import redact_entities, redact_pii

logger = structlog.get_logger(__name__)


class RedisCheckpointStore:
    """Persists DAG state and latency telemetry to Redis with graceful in-memory fallback."""

    def __init__(
        self,
        redis_url: str = "redis://redis:6379/0",
        ttl_sec: int = 3600,
        enable_remote: bool = True,
    ) -> None:
        self.redis_url = redis_url
        self.ttl_sec = ttl_sec
        self._enable_remote = enable_remote
        self._client: aioredis.Redis | None = None
        self._memory_fallback: dict[str, str] = {}

    async def connect(self) -> bool:
        if not self._enable_remote:
            return False
        try:
            client = aioredis.from_url(
                self.redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=0.5,
                socket_timeout=0.5,
            )
            await client.ping()
            self._client = client
            return True
        except Exception as exc:
            logger.debug("redis_unavailable_using_local_store", url=self.redis_url, error=str(exc))
            self._client = None
            return False

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def save_dag(self, dag: EpisodicIntentDAG) -> None:
        key = f"fda:dag:{dag.session_id}"
        sanitized_nodes = [
            node.model_copy(
                update={
                    "utterance_span": redact_pii(node.utterance_span),
                    "entities": redact_entities(node.entities),
                }
            )
            for node in dag.nodes
        ]
        redacted_dag = dag.model_copy(update={"nodes": sanitized_nodes})
        payload = redacted_dag.model_dump_json()
        await self._set_value(key, payload)

    async def load_dag(self, session_id: str) -> EpisodicIntentDAG | None:
        raw = await self._get_value(f"fda:dag:{session_id}")
        if not raw:
            return None
        return EpisodicIntentDAG.model_validate_json(raw)

    async def append_latency_sample(self, session_id: str, sample: LatencyTelemetry) -> None:
        key = f"fda:latency:{session_id}"
        existing_raw = await self._get_value(key)
        history: list[dict[str, Any]] = json.loads(existing_raw) if existing_raw else []
        history.append(sample.model_dump())
        if len(history) > 200:
            history = history[-200:]
        await self._set_value(key, json.dumps(history))

    async def get_latency_history(self, session_id: str) -> list[LatencyTelemetry]:
        raw = await self._get_value(f"fda:latency:{session_id}")
        if not raw:
            return []
        items = json.loads(raw)
        return [LatencyTelemetry.model_validate(item) for item in items]

    async def _set_value(self, key: str, value: str) -> None:
        self._memory_fallback[key] = value
        if self._client is not None:
            try:
                await self._client.set(key, value, ex=self.ttl_sec)
            except Exception as exc:
                logger.warning("redis_write_error", key=key, error=str(exc))

    async def _get_value(self, key: str) -> str | None:
        if self._client is not None:
            try:
                val = await self._client.get(key)
                if val is not None:
                    return val
            except Exception as exc:
                logger.warning("redis_read_error", key=key, error=str(exc))
        return self._memory_fallback.get(key)
