"""Autonomous Calling Bot Finite-State Machine and conversational policy orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, replace
import time

from services.agent_core.bot.persona import BotPersona, PersonaRegistry, load_persona_registry
from services.agent_core.contracts.protocol_v2 import (
    BotLifecycleState,
    BotStateChangedEvent,
)
from services.agent_core.event_bus import EventBus, Plane
from services.agent_core.memory.intent_dag import IntentDAGManager
from services.agent_core.schemas import IntentNode, ReconciliationOp, ReconciliationResult


class BotStateMachine:
    """Manages caller-facing bot states and dynamic conversational directives."""

    def __init__(
        self,
        event_bus: EventBus,
        registry: PersonaRegistry | None = None,
        persona_id: str | None = None,
    ) -> None:
        self._bus = event_bus
        self._registry = registry or load_persona_registry()
        self._persona: BotPersona = self._registry.get(persona_id)
        self._state: BotLifecycleState = "IDLE"
        self._last_turn_id: str = ""
        self._barge_in_recovery_active: bool = False
        self._last_committed_prefix: str = ""
        self._last_dropped_suffix: str = ""

    @property
    def state(self) -> BotLifecycleState:
        return self._state

    @property
    def persona(self) -> BotPersona:
        return self._persona

    def set_persona(
        self,
        persona_id: str,
        voice_id: str | None = None,
        verbosity: str | None = None,
        interruption_sensitivity: str | None = None,
    ) -> BotPersona:
        base = self._registry.get(persona_id)
        updated = base
        if voice_id and voice_id != updated.voice_id:
            updated = replace(updated, voice_id=voice_id)
        if verbosity in ("concise", "balanced", "detailed"):
            updated = replace(updated, verbosity=verbosity)
        if interruption_sensitivity in ("low", "medium", "high"):
            updated = replace(updated, interruption_sensitivity=interruption_sensitivity)
        self._persona = updated
        return self._persona

    async def transition(
        self,
        new_state: BotLifecycleState,
        reason: str,
        turn_id: str = "",
        audio_rms: float = 0.0,
        timestamp_ms: int | None = None,
    ) -> BotStateChangedEvent:
        self._state = new_state
        if turn_id:
            self._last_turn_id = turn_id
        event = BotStateChangedEvent(
            state=new_state,
            reason=reason,
            turn_id=turn_id or self._last_turn_id,
            timestamp_ms=timestamp_ms if timestamp_ms is not None else int(time.time() * 1000),
            audio_rms=max(0.0, min(1.0, float(audio_rms))),
        )
        await self._bus.publish_immediate(Plane.CONTROL, "bot.state_changed", event)
        return event

    def record_barge_in_rollback(self, committed_prefix: str, dropped_suffix: str) -> None:
        self._barge_in_recovery_active = True
        self._last_committed_prefix = committed_prefix.replace("[INTERRUPTED_BY_USER]", "").strip()
        self._last_dropped_suffix = dropped_suffix.strip()

    def clear_barge_in_recovery(self) -> None:
        self._barge_in_recovery_active = False
        self._last_committed_prefix = ""
        self._last_dropped_suffix = ""

    def greeting_line(self) -> str:
        return self._persona.greeting_text

    def confirmation_spoken_prompt(self, tool_name: str, entities: dict[str, object]) -> str:
        env = entities.get("environment") or entities.get("target_node") or "the target system"
        if tool_name == "deploy":
            return f"I've sent a confirmation prompt to your screen for deploying to {env}. Tap approve whenever you're ready."
        return f"I've sent an approval card to your screen for running {tool_name}. Tap approve whenever you're ready."

    def build_behavior_context(
        self,
        dag: IntentDAGManager,
        reconcile_results: list[ReconciliationResult] | None = None,
    ) -> str:
        """Builds clean conversational style directives without leaking untrusted caller text or internal IDs."""
        lines: list[str] = [f"Persona ({self._persona.display_name}): {self._persona.system_style_directive}"]
        if self._persona.verbosity == "concise":
            lines.append("Keep spoken answers brief and direct (1 to 3 clear sentences) unless code or detail is requested.")
        elif self._persona.verbosity == "detailed":
            lines.append("Provide thorough explanations and include complete runnable code when asked.")
        else:
            lines.append(f"Verbosity preference: {self._persona.verbosity}.")

        if self._barge_in_recovery_active:
            lines.append(
                "Caller interrupted your previous response. "
                "Do NOT repeat already spoken words; briefly acknowledge the pivot and respond cleanly."
            )

        if reconcile_results:
            ops = {r.operation for r in reconcile_results}
            if ReconciliationOp.SUPERSEDE in ops and ReconciliationOp.APPEND_QUEUE in ops:
                lines.append(
                    "The caller pivoted their primary request and queued a secondary task. "
                    "Explicitly acknowledge both the active pivot and the queued item in one crisp breath."
                )
            elif ReconciliationOp.SUPERSEDE in ops:
                lines.append("Briefly confirm the updated request naturally before continuing.")

        pending = dag.pending_intents()
        if pending:
            lines.append(
                f"There are {len(pending)} follow-up task(s) queued to handle right after this turn."
            )

        return "\n".join(lines)

    @staticmethod
    def next_pending_transition_line(promoted: IntentNode | None) -> str | None:
        if promoted is None:
            return None
        return f"That's done—moving on to {promoted.utterance_span}."
