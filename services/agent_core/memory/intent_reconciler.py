"""Pre/post-pause Intent DAG Reconciler (Section 5.3: MERGE | SUPERSEDE | APPEND_QUEUE)."""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any

import httpx
import structlog

from services.agent_core.memory.intent_dag import IntentDAGManager
from services.agent_core.schemas import (
    IntentNode,
    IntentStatus,
    ReconciliationOp,
    ReconciliationResult,
)

logger = structlog.get_logger(__name__)

_SUPERSEDE_CUES = (
    "wait, actually",
    "wait actually",
    "actually",
    "instead",
    "never mind",
    "nevermind",
    "scratch that",
    "no, ",
    "no ",
    "forget ",
    "cancel ",
    "straight to ",
)

_STACK_SPLIT_PATTERN = re.compile(
    r"\b(?:and also|and don't forget to|don't forget to|and remind me to|also|plus|and then|as well as)\b",
    flags=re.IGNORECASE,
)

_REFINEMENT_PREFIXES = (
    "for ",
    "on ",
    "at ",
    "by ",
    "with ",
    "in ",
    "to ",
    "before ",
    "after ",
    "during ",
    "tomorrow",
    "next ",
    "this ",
)


def extract_entities(text: str) -> dict[str, Any]:
    """Extracts structured domain entities (targets, environments, actions, time constraints)."""
    lower = text.lower()
    entities: dict[str, Any] = {}

    node_match = re.search(r"\b(?:server|node)\s+([a-z0-9_-]+)\b", lower)
    if node_match:
        entities["target_node"] = f"node_{node_match.group(1)}"

    service_match = re.search(r"\bservice\s+([a-z0-9_-]+)\b", lower)
    if service_match:
        entities["target_service"] = f"service_{service_match.group(1)}"

    if "staging" in lower:
        entities["environment"] = "staging"
    elif "prod" in lower or "production" in lower:
        entities["environment"] = "production"

    city_match = re.search(r"\bto\s+(delhi|mumbai|dubai|london|new york|bangalore|tokyo)\b", lower)
    if city_match:
        entities["destination"] = city_match.group(1).title()

    time_match = re.search(
        r"\b((?:(?:next|this)\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)(?:\s+(?:morning|afternoon|evening))?|tomorrow(?:\s+(?:morning|evening))?)\b",
        text,
        flags=re.IGNORECASE,
    )
    if time_match:
        entities["time_constraint"] = time_match.group(1)

    if re.search(r"\blogs?\b", lower):
        entities["action"] = "check_logs"
    elif re.search(r"\b(?:memory|ram)\b", lower):
        entities["action"] = "get_memory_stats"
    elif re.search(r"\bcpu\b", lower):
        entities["action"] = "get_cpu_stats"
    elif re.search(r"\b(?:deploy|push)\b", lower):
        entities["action"] = "deploy"
    elif re.search(r"\b(?:flight|book)\b", lower):
        entities["action"] = "book_flight"
    elif re.search(r"\b(?:notify|qa)\b", lower) or ("channel" in lower and "message" in lower):
        entities["action"] = "notify_channel"
        if re.search(r"\bqa\b", lower):
            entities["channel"] = "qa"
    elif re.search(r"\b(?:check|pull)\b", lower) and (
        entities or any(tok in lower for tok in ("node", "server", "service", "cluster", "billing", "latency"))
    ):
        entities["action"] = "inspect"

    return entities


def is_actionable_utterance(
    text: str,
    dag: IntentDAGManager,
    is_post_pause_continuation: bool = False,
) -> bool:
    """Distinguishes actionable/multi-context tasks from casual chitchat or general Q&A."""
    cleaned = text.strip()
    if not cleaned:
        return False
    if extract_entities(cleaned):
        return True
    if _STACK_SPLIT_PATTERN.search(cleaned):
        return True
    lower = cleaned.lower().lstrip(".,…— ")
    has_active_or_pending = bool(dag.active_intents() or dag.pending_intents())
    if is_post_pause_continuation and has_active_or_pending:
        return True
    if has_active_or_pending and (
        any(cue in lower for cue in _SUPERSEDE_CUES)
        or any(lower.startswith(p) for p in _REFINEMENT_PREFIXES)
        or cleaned.startswith("...")
    ):
        return True
    return False


_CONFLICT_SLOTS = (
    "time_constraint",
    "target_node",
    "target_service",
    "environment",
    "destination",
)


_REPAIR_FILLER_RE = re.compile(r"^(?:um+|uh+|er+|make it|change to|switch to)\b", flags=re.IGNORECASE)


def _has_slot_conflict(
    primary_active: IntentNode,
    new_entities: dict[str, Any],
    clause_lower: str,
    ts: int,
    previous_partial: str,
    window_ms: float,
) -> bool:
    """Returns True when a post-pause or repair clause overwrites an unresolved active slot within window."""
    if primary_active.status not in (IntentStatus.ACTIVE, IntentStatus.PENDING):
        return False

    within_window = bool(previous_partial.strip()) or (
        abs(ts - primary_active.timestamp_ms) <= window_ms
    )
    if not within_window:
        return False

    # Standalone fresh multi-turn commands ("Check node c4") with no post-pause context
    # should create NEW_INTENT rather than overwriting unrelated prior active/queued topics,
    # unless it's a short repair/hesitation clause or explicit post-pause continuation.
    is_post_pause_or_repair = (
        bool(previous_partial.strip())
        or ("action" not in new_entities)
        or bool(_REPAIR_FILLER_RE.match(clause_lower))
    )
    if not is_post_pause_or_repair:
        return False

    for slot in _CONFLICT_SLOTS:
        old_val = primary_active.entities.get(slot)
        new_val = new_entities.get(slot)
        if old_val and new_val and str(old_val).strip().lower() != str(new_val).strip().lower():
            return True
    return False


class IntentReconciler:
    """Reconciles pre-pause and post-pause utterances into EpisodicIntentDAG mutations."""

    def __init__(
        self,
        reconciler_url: str | None = None,
        reconciler_model: str = "Qwen/Qwen2.5-3B-Instruct",
        use_remote_llm: bool = False,
        timeout_ms: float = 25.0,
        reconciliation_window_ms: float = 15000.0,
    ) -> None:
        self.reconciler_url = reconciler_url
        self.reconciler_model = reconciler_model
        self.use_remote_llm = use_remote_llm
        self.timeout_sec = max(0.02, timeout_ms / 1000.0)
        self.reconciliation_window_ms = max(1000.0, reconciliation_window_ms)
        self._http_client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(
                timeout=self.timeout_sec,
                limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
            )
        return self._http_client

    async def close(self) -> None:
        if self._http_client is not None and not self._http_client.is_closed:
            await self._http_client.aclose()
            self._http_client = None

    async def reconcile(
        self,
        dag: IntentDAGManager,
        previous_partial: str,
        new_utterance: str,
        timestamp_ms: int | None = None,
    ) -> list[ReconciliationResult]:
        """Evaluates (previous_partial, new_utterance, DAG) and applies DAG transitions."""
        t0 = time.perf_counter_ns()
        ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)

        cleaned_new = new_utterance.strip()
        if not cleaned_new:
            return []

        if self.use_remote_llm and self.reconciler_url:
            # Skip sub-200ms remote reconciler attempts against local CPU Ollama endpoints (doomed to time out & churn sockets)
            is_local_ollama = "127.0.0.1:11434" in self.reconciler_url or "localhost:11434" in self.reconciler_url
            if not (is_local_ollama and self.timeout_sec < 0.2):
                remote_res = await self._try_remote_reconcile(dag, previous_partial, cleaned_new, ts, t0)
                if remote_res is not None:
                    return remote_res

        return self._reconcile_deterministic(dag, previous_partial, cleaned_new, ts, t0)

    async def _try_remote_reconcile(
        self,
        dag: IntentDAGManager,
        previous_partial: str,
        new_utterance: str,
        ts: int,
        t0_ns: int,
    ) -> list[ReconciliationResult] | None:
        assert self.reconciler_url is not None
        payload = {
            "model": self.reconciler_model,
            "temperature": 0.0,
            "max_tokens": 180,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Classify pause continuation as JSON with keys: "
                        "operations (list of {op: MERGE|SUPERSEDE|APPEND_QUEUE|NEW_INTENT, "
                        "target_intent_id, span, entities})."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "previous_partial": previous_partial,
                            "new_utterance": new_utterance,
                            "active_nodes": [n.model_dump() for n in dag.active_intents()[:4]],
                        }
                    ),
                },
            ],
        }
        try:
            client = self._get_client()
            resp = await asyncio.wait_for(
                client.post(f"{self.reconciler_url.rstrip('/')}/chat/completions", json=payload),
                timeout=self.timeout_sec,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            cleaned_json = content.strip()
            if cleaned_json.startswith("```"):
                cleaned_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned_json, flags=re.DOTALL).strip()
            parsed = json.loads(cleaned_json)
            ops = parsed.get("operations", [])
            if not isinstance(ops, list) or not ops:
                return None
            return self._apply_structured_ops(dag, ops, ts, t0_ns)
        except Exception as exc:
            logger.debug("remote_reconciler_fallback_deterministic", error=str(exc))
            return None

    def _apply_structured_ops(
        self,
        dag: IntentDAGManager,
        ops: list[dict[str, Any]],
        ts: int,
        t0_ns: int,
    ) -> list[ReconciliationResult]:
        results: list[ReconciliationResult] = []
        for item in ops:
            op = ReconciliationOp(item["op"])
            span = str(item["span"])
            entities = dict(item.get("entities") or extract_entities(span))
            target_id = item.get("target_intent_id")
            cancelled: list[str] = []

            if op == ReconciliationOp.MERGE and target_id:
                node = dag.merge_intent(target_id, span, entities, timestamp_ms=ts)
            elif op == ReconciliationOp.SUPERSEDE and target_id:
                node = dag.supersede_intent(target_id, span, entities, timestamp_ms=ts)
                cancelled.append(target_id)
            elif op == ReconciliationOp.APPEND_QUEUE:
                node = dag.append_pending_intent(span, entities, timestamp_ms=ts)
            else:
                node = dag.add_intent(span, entities, status=IntentStatus.ACTIVE, timestamp_ms=ts)

            elapsed_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
            results.append(
                ReconciliationResult(
                    operation=op,
                    target_intent_id=node.intent_id,
                    utterance_span=node.utterance_span,
                    entities=node.entities,
                    cancelled_intent_ids=cancelled,
                    latency_ms=round(elapsed_ms, 3),
                )
            )
        return results

    def _reconcile_deterministic(
        self,
        dag: IntentDAGManager,
        previous_partial: str,
        new_utterance: str,
        ts: int,
        t0_ns: int,
    ) -> list[ReconciliationResult]:
        results: list[ReconciliationResult] = []
        normalized_new = new_utterance.lstrip(" .,…—-").strip()

        # Split compound multi-clause turn on stacking connectors ("and also", "and don't forget to", etc.)
        raw_clauses = [c.strip(" ,.…—") for c in _STACK_SPLIT_PATTERN.split(normalized_new) if c.strip(" ,.…—")]
        if not raw_clauses:
            raw_clauses = [normalized_new]

        starts_with_stack = _STACK_SPLIT_PATTERN.match(normalized_new) is not None

        # Ensure pre-pause partial is anchored as an intent if DAG is still empty
        if previous_partial.strip() and not dag.active_intents() and not dag.snapshot().nodes:
            prev_clean = previous_partial.strip(" .")
            prev_entities = extract_entities(prev_clean)
            base_node = dag.add_intent(
                utterance_span=prev_clean,
                entities=prev_entities,
                status=IntentStatus.ACTIVE,
                priority=1,
                timestamp_ms=ts,
            )
            results.append(
                ReconciliationResult(
                    operation=ReconciliationOp.NEW_INTENT,
                    target_intent_id=base_node.intent_id,
                    utterance_span=base_node.utterance_span,
                    entities=base_node.entities,
                    latency_ms=round((time.perf_counter_ns() - t0_ns) / 1_000_000.0, 3),
                )
            )

        for idx, clause in enumerate(raw_clauses):
            clause_lower = clause.lower().lstrip("., ")
            entities = extract_entities(clause)
            active_nodes = dag.active_intents()
            primary_active: IntentNode | None = active_nodes[0] if active_nodes else None

            if idx > 0 or (idx == 0 and primary_active is not None and starts_with_stack):
                # Stacked secondary request -> APPEND_QUEUE linked to active node
                deps = [primary_active.intent_id] if primary_active else []
                # Inherit target_node if omitted in stacked clause ("and also give me the memory stats")
                if "target_node" not in entities and primary_active and "target_node" in primary_active.entities:
                    entities["target_node"] = primary_active.entities["target_node"]

                node = dag.append_pending_intent(
                    utterance_span=clause,
                    entities=entities,
                    depends_on=deps,
                    priority=max(2, idx + 1),
                    timestamp_ms=ts + idx,
                )
                results.append(
                    ReconciliationResult(
                        operation=ReconciliationOp.APPEND_QUEUE,
                        target_intent_id=node.intent_id,
                        utterance_span=node.utterance_span,
                        entities=node.entities,
                        latency_ms=round((time.perf_counter_ns() - t0_ns) / 1_000_000.0, 3),
                    )
                )
                continue

            is_cue_supersede = any(cue in clause_lower for cue in _SUPERSEDE_CUES)
            is_slot_conflict = (
                primary_active is not None
                and _has_slot_conflict(
                    primary_active=primary_active,
                    new_entities=entities,
                    clause_lower=clause_lower,
                    ts=ts,
                    previous_partial=previous_partial,
                    window_ms=self.reconciliation_window_ms,
                )
            )
            if primary_active is not None and (is_cue_supersede or is_slot_conflict):
                merged_entities = dict(entities)
                if "action" not in merged_entities and "action" in primary_active.entities:
                    merged_entities["action"] = primary_active.entities["action"]
                node = dag.supersede_intent(
                    old_intent_id=primary_active.intent_id,
                    new_utterance_span=clause,
                    new_entities=merged_entities,
                    priority=1,
                    timestamp_ms=ts,
                )
                results.append(
                    ReconciliationResult(
                        operation=ReconciliationOp.SUPERSEDE,
                        target_intent_id=node.intent_id,
                        utterance_span=node.utterance_span,
                        entities=node.entities,
                        cancelled_intent_ids=[primary_active.intent_id],
                        latency_ms=round((time.perf_counter_ns() - t0_ns) / 1_000_000.0, 3),
                    )
                )
                continue

            is_refinement = (
                primary_active is not None
                and (
                    any(clause_lower.startswith(p) for p in _REFINEMENT_PREFIXES)
                    or clause.startswith("...")
                )
            )
            if primary_active is not None and is_refinement:
                node = dag.merge_intent(
                    target_intent_id=primary_active.intent_id,
                    additional_span=clause.lstrip(". "),
                    entities_patch=entities,
                    timestamp_ms=ts,
                )
                results.append(
                    ReconciliationResult(
                        operation=ReconciliationOp.MERGE,
                        target_intent_id=node.intent_id,
                        utterance_span=node.utterance_span,
                        entities=node.entities,
                        latency_ms=round((time.perf_counter_ns() - t0_ns) / 1_000_000.0, 3),
                    )
                )
                continue

            # If identical active intent already exists (e.g. THINKING_PAUSE -> END_OF_TURN promotion), reuse it
            if (
                primary_active is not None
                and primary_active.utterance_span.strip().lower() == clause_lower.rstrip(".!?")
            ):
                results.append(
                    ReconciliationResult(
                        operation=ReconciliationOp.NEW_INTENT,
                        target_intent_id=primary_active.intent_id,
                        utterance_span=primary_active.utterance_span,
                        entities=primary_active.entities,
                        latency_ms=round((time.perf_counter_ns() - t0_ns) / 1_000_000.0, 3),
                    )
                )
                continue

            # Fresh standalone intent
            node = dag.add_intent(
                utterance_span=clause,
                entities=entities,
                status=IntentStatus.ACTIVE,
                priority=1,
                timestamp_ms=ts,
            )
            results.append(
                ReconciliationResult(
                    operation=ReconciliationOp.NEW_INTENT,
                    target_intent_id=node.intent_id,
                    utterance_span=node.utterance_span,
                    entities=node.entities,
                    latency_ms=round((time.perf_counter_ns() - t0_ns) / 1_000_000.0, 3),
                )
            )

        return results
