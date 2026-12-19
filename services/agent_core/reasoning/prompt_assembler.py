"""Dynamic system prompt builder injecting Active & Pending Episodic Intent DAG nodes."""

from __future__ import annotations

import hashlib
import json

from services.agent_core.memory.dual_horizon_store import DualHorizonStore
from services.agent_core.memory.intent_dag import IntentDAGManager
from services.agent_core.schemas import IntentStatus


class PromptAssembler:
    """Builds deterministic prefix-cache-friendly prompts from Committed History and Intent DAG."""

    BASE_SYSTEM_PROMPT = (
        "You are a concise, real-time full-duplex voice and video assistant. "
        "Respond in crisp, speakable sentences. Honor ACTIVE user intents first, "
        "ignore SUPERSEDED intents completely, and acknowledge or queue PENDING intents."
    )

    def build_messages(
        self,
        store: DualHorizonStore,
        dag: IntentDAGManager,
        latest_user_utterance: str = "",
        extra_context: str = "",
    ) -> list[dict[str, str]]:
        snapshot = dag.snapshot()
        active_lines = [
            f"- [{n.intent_id}] {n.utterance_span} (entities={json.dumps(n.entities, sort_keys=True)})"
            for n in snapshot.nodes
            if n.status == IntentStatus.ACTIVE
        ]
        pending_lines = [
            f"- [{n.intent_id}, priority={n.priority}, depends_on={n.depends_on}] {n.utterance_span}"
            for n in snapshot.nodes
            if n.status == IntentStatus.PENDING
        ]
        superseded_lines = [
            f"- [{n.intent_id} -> {n.superseded_by}] {n.utterance_span}"
            for n in snapshot.nodes
            if n.status == IntentStatus.SUPERSEDED
        ]

        dag_block = (
            "### Episodic Intent DAG\n"
            f"DAG Version: {snapshot.dag_version}\n"
            f"ACTIVE Intents:\n{chr(10).join(active_lines) or '- None'}\n"
            f"PENDING Queue:\n{chr(10).join(pending_lines) or '- None'}\n"
            f"SUPERSEDED (DO NOT EXECUTE):\n{chr(10).join(superseded_lines) or '- None'}"
        )
        if extra_context:
            dag_block = f"{dag_block}\n\n### Tool / Visual Context\n{extra_context}"

        messages: list[dict[str, str]] = [
            {"role": "system", "content": f"{self.BASE_SYSTEM_PROMPT}\n\n{dag_block}"},
        ]
        messages.extend(store.to_llm_messages())
        if latest_user_utterance.strip():
            last_user = messages[-1] if messages else {}
            if last_user.get("role") != "user" or last_user.get("content") != latest_user_utterance.strip():
                messages.append({"role": "user", "content": latest_user_utterance.strip()})
        return messages

    @staticmethod
    def compute_context_signature(dag: IntentDAGManager, utterance: str) -> str:
        snap = dag.snapshot()
        relevant = [
            (n.intent_id, n.status.value, n.utterance_span, tuple(sorted(n.entities.items())))
            for n in snap.nodes
            if n.status in (IntentStatus.ACTIVE, IntentStatus.PENDING)
        ]
        raw = json.dumps({"dag": relevant, "utterance": utterance.strip().lower()}, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
