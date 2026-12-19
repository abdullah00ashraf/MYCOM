"""Episodic Intent DAG state manager with cycle checking and priority promotion."""

from __future__ import annotations

import threading
import time
from typing import Any

from services.agent_core.schemas import EpisodicIntentDAG, IntentNode, IntentStatus


class IntentDAGManager:
    """Maintains multi-context user intents across pauses, revisions, and stacked tasks."""

    def __init__(self, session_id: str, max_nodes: int = 40) -> None:
        self.session_id = session_id
        self.max_nodes = max(10, max_nodes)
        self._lock = threading.RLock()
        self._dag_version = 0
        self._counter = 0
        self._nodes: dict[str, IntentNode] = {}
        self._order: list[str] = []

    @property
    def dag_version(self) -> int:
        with self._lock:
            return self._dag_version

    def _next_id(self) -> str:
        self._counter += 1
        return f"int_{self._counter:02d}"

    def add_intent(
        self,
        utterance_span: str,
        entities: dict[str, Any] | None = None,
        status: IntentStatus = IntentStatus.ACTIVE,
        priority: int = 1,
        depends_on: list[str] | None = None,
        timestamp_ms: int | None = None,
    ) -> IntentNode:
        with self._lock:
            deps = list(depends_on or [])
            self._validate_dependencies(new_id=None, deps=deps)

            intent_id = self._next_id()
            ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)

            # Keep single primary ACTIVE intent at priority 1 unless explicitly stacked
            if status == IntentStatus.ACTIVE:
                for existing_id in self._order:
                    existing = self._nodes[existing_id]
                    if existing.status == IntentStatus.ACTIVE and existing.priority >= priority:
                        self._nodes[existing_id] = existing.model_copy(
                            update={"status": IntentStatus.PENDING, "priority": max(2, existing.priority + 1)}
                        )

            node = IntentNode(
                intent_id=intent_id,
                utterance_span=utterance_span.strip(),
                status=status,
                priority=priority,
                depends_on=deps,
                entities=dict(entities or {}),
                timestamp_ms=ts,
            )
            self._nodes[intent_id] = node
            self._order.append(intent_id)
            self._dag_version += 1
            self._compact_archive()
            return node

    def merge_intent(
        self,
        target_intent_id: str,
        additional_span: str,
        entities_patch: dict[str, Any] | None = None,
        timestamp_ms: int | None = None,
    ) -> IntentNode:
        with self._lock:
            if target_intent_id not in self._nodes:
                raise KeyError(f"Unknown intent_id: {target_intent_id}")
            node = self._nodes[target_intent_id]
            merged_entities = dict(node.entities)
            if entities_patch:
                merged_entities.update(entities_patch)

            merged_span = f"{node.utterance_span} {additional_span.strip()}".strip()
            ts = timestamp_ms if timestamp_ms is not None else node.timestamp_ms
            updated = node.model_copy(
                update={
                    "utterance_span": merged_span,
                    "entities": merged_entities,
                    "timestamp_ms": ts,
                }
            )
            self._nodes[target_intent_id] = updated
            self._dag_version += 1
            return updated

    def supersede_intent(
        self,
        old_intent_id: str,
        new_utterance_span: str,
        new_entities: dict[str, Any] | None = None,
        priority: int = 1,
        timestamp_ms: int | None = None,
    ) -> IntentNode:
        with self._lock:
            if old_intent_id not in self._nodes:
                raise KeyError(f"Unknown intent_id: {old_intent_id}")

            new_id = self._next_id()
            ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)

            old_node = self._nodes[old_intent_id]
            self._nodes[old_intent_id] = old_node.model_copy(
                update={
                    "status": IntentStatus.SUPERSEDED,
                    "superseded_by": new_id,
                }
            )

            # Rewire any pending dependents from old_intent_id to the superseding active intent
            for nid in self._order:
                dep_node = self._nodes[nid]
                if old_intent_id in dep_node.depends_on and dep_node.status == IntentStatus.PENDING:
                    rewired = [new_id if d == old_intent_id else d for d in dep_node.depends_on]
                    self._nodes[nid] = dep_node.model_copy(update={"depends_on": rewired})

            new_node = IntentNode(
                intent_id=new_id,
                utterance_span=new_utterance_span.strip(),
                status=IntentStatus.ACTIVE,
                priority=priority,
                entities=dict(new_entities or {}),
                timestamp_ms=ts,
            )
            self._nodes[new_id] = new_node
            self._order.append(new_id)
            self._dag_version += 1
            self._compact_archive()
            return new_node

    def append_pending_intent(
        self,
        utterance_span: str,
        entities: dict[str, Any] | None = None,
        depends_on: list[str] | None = None,
        priority: int = 2,
        timestamp_ms: int | None = None,
    ) -> IntentNode:
        with self._lock:
            deps = list(depends_on or [])
            if not deps:
                active = self.active_intents()
                if active:
                    deps = [active[0].intent_id]
            return self.add_intent(
                utterance_span=utterance_span,
                entities=entities,
                status=IntentStatus.PENDING,
                priority=max(2, priority),
                depends_on=deps,
                timestamp_ms=timestamp_ms,
            )

    def resolve_intent(self, intent_id: str) -> IntentNode | None:
        """Marks `intent_id` RESOLVED and promotes the next unblocked PENDING node."""
        with self._lock:
            if intent_id not in self._nodes:
                raise KeyError(f"Unknown intent_id: {intent_id}")

            self._nodes[intent_id] = self._nodes[intent_id].model_copy(
                update={"status": IntentStatus.RESOLVED}
            )
            self._dag_version += 1

            # Promote highest-priority PENDING node whose dependencies are satisfied
            candidates = [
                self._nodes[nid]
                for nid in self._order
                if self._nodes[nid].status == IntentStatus.PENDING and self._deps_satisfied(self._nodes[nid])
            ]
            if not candidates:
                return None

            candidates.sort(key=lambda n: (n.priority, n.timestamp_ms))
            promoted = candidates[0].model_copy(update={"status": IntentStatus.ACTIVE, "priority": 1})
            self._nodes[promoted.intent_id] = promoted
            self._dag_version += 1
            return promoted

    def active_intents(self) -> list[IntentNode]:
        with self._lock:
            return [
                self._nodes[nid]
                for nid in self._order
                if self._nodes[nid].status == IntentStatus.ACTIVE
            ]

    def pending_intents(self) -> list[IntentNode]:
        with self._lock:
            pending = [
                self._nodes[nid]
                for nid in self._order
                if self._nodes[nid].status == IntentStatus.PENDING
            ]
            pending.sort(key=lambda n: (n.priority, n.timestamp_ms))
            return pending

    def get_node(self, intent_id: str) -> IntentNode | None:
        with self._lock:
            return self._nodes.get(intent_id)

    def snapshot(self) -> EpisodicIntentDAG:
        with self._lock:
            return EpisodicIntentDAG(
                session_id=self.session_id,
                dag_version=self._dag_version,
                nodes=[self._nodes[nid] for nid in self._order],
            )

    def restore_snapshot(self, dag: EpisodicIntentDAG) -> None:
        """Rehydrates DAG state from a persisted checkpoint after WS/ICE reconnect."""
        with self._lock:
            self.session_id = dag.session_id
            self._dag_version = dag.dag_version
            self._nodes = {n.intent_id: n for n in dag.nodes}
            self._order = [n.intent_id for n in dag.nodes]
            max_num = 0
            for nid in self._order:
                if nid.startswith("int_") and nid[4:].isdigit():
                    max_num = max(max_num, int(nid[4:]))
            self._counter = max_num

    def _deps_satisfied(self, node: IntentNode) -> bool:
        for dep_id in node.depends_on:
            dep = self._nodes.get(dep_id)
            if dep is None:
                continue
            if dep.status not in (IntentStatus.RESOLVED, IntentStatus.SUPERSEDED):
                return False
        return True

    def _compact_archive(self) -> None:
        """Bounds DAG memory growth over long calls by archiving oldest completed/superseded leaves."""
        if len(self._order) <= self.max_nodes:
            return
        protected_deps = {
            dep
            for nid in self._order
            if self._nodes[nid].status in (IntentStatus.ACTIVE, IntentStatus.PENDING)
            for dep in self._nodes[nid].depends_on
        }
        for nid in list(self._order):
            if len(self._order) <= self.max_nodes:
                break
            node = self._nodes[nid]
            if node.status in (IntentStatus.RESOLVED, IntentStatus.SUPERSEDED) and nid not in protected_deps:
                self._order.remove(nid)
                self._nodes.pop(nid, None)

    def _validate_dependencies(self, new_id: str | None, deps: list[str]) -> None:
        for dep_id in deps:
            if dep_id not in self._nodes:
                raise ValueError(f"Dependency intent_id '{dep_id}' does not exist")
            if new_id is not None and dep_id == new_id:
                raise ValueError("Intent cannot depend on itself")
