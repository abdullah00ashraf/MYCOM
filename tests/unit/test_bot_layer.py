"""Unit tests for Track 1 Autonomous Calling Bot layer (personas, sanitizer, FSM, timers, suffix resume)."""

from __future__ import annotations

import asyncio

import pytest

from services.agent_core.bot.persona import load_persona_registry, sensitivity_to_barge_threshold
from services.agent_core.bot.proactive_timers import ProactiveTimers
from services.agent_core.bot.speech_formatter import StreamingSpeechSanitizer, sanitize_for_speech
from services.agent_core.bot.state_machine import BotStateMachine
from services.agent_core.event_bus import EventBus
from services.agent_core.memory.dual_horizon_store import DualHorizonStore
from services.agent_core.memory.intent_dag import IntentDAGManager
from services.agent_core.memory.intent_reconciler import IntentReconciler
from services.agent_core.memory.rollback_engine import RollbackEngine
from services.agent_core.schemas import SpeculativeToken
from services.agent_core.synthesis.prosodic_recovery import ProsodicRecoveryEngine


def test_persona_registry_loads_three_personas_and_maps_sensitivity() -> None:
    reg = load_persona_registry()
    personas = {p.persona_id for p in reg.list_personas()}
    assert {"aria_ops", "dev_copilot", "concierge_warm"}.issubset(personas)

    aria = reg.get("aria_ops")
    copilot = reg.get("dev_copilot")
    warm = reg.get("concierge_warm")
    assert aria.voice_id == "af_heart"
    assert sensitivity_to_barge_threshold(copilot.interruption_sensitivity) < sensitivity_to_barge_threshold(
        aria.interruption_sensitivity
    )
    assert sensitivity_to_barge_threshold(warm.interruption_sensitivity) > sensitivity_to_barge_threshold(
        aria.interruption_sensitivity
    )


def test_streaming_speech_sanitizer_strips_markdown_urls_and_json_incrementally() -> None:
    sanitizer = StreamingSpeechSanitizer()
    chunks = [
        "## Status\n",
        "Check **serv",
        "er** `node_a",
        "` and ",
        "[dashboard](https://",
        "ops.example.com/logs)",
        " payload ",
        '{"cpu":',
        ' 0.42} done.',
    ]
    emitted_parts: list[str] = []
    for chunk in chunks:
        emitted_parts.append(sanitizer.push(chunk))
    emitted_parts.append(sanitizer.flush())

    # Streaming emits words incrementally BEFORE stream ends (no full-sentence blocking)
    assert any("serv" in part or "er" in part for part in emitted_parts[:-1])

    combined = sanitize_for_speech("".join(chunks))
    for forbidden in ("**", "`", "##", "https://", "{", "}", "[dashboard]"):
        assert forbidden not in combined
    assert "server" in combined
    assert "node_a" in combined
    assert "dashboard" in combined
    assert "structured details on screen" in combined


@pytest.mark.asyncio
async def test_bot_state_machine_lifecycle_recovery_and_queue_narration() -> None:
    bus = EventBus()
    await bus.start()
    events = []
    bus.subscribe("bot.state_changed", events.append)

    try:
        fsm = BotStateMachine(event_bus=bus)
        assert fsm.state == "IDLE"
        ev1 = await fsm.transition("GREETING", "call_started", turn_id="turn_greet", audio_rms=0.22)
        assert ev1.state == "GREETING"

        await fsm.transition("SPEAKING", "tts_active", turn_id="turn_0001")
        await fsm.transition("BACKCHANNEL_ACK", "user_uh_huh", turn_id="turn_0001")
        await fsm.transition("SPEAKING", "resume_smooth", turn_id="turn_0001")
        await fsm.transition("RECOVERING_BARGE_IN", "hard_barge_in", turn_id="turn_0001")

        fsm.record_barge_in_rollback("I checked [INTERRUPTED_BY_USER]", "server alpha logs")
        dag = IntentDAGManager("fsm_sess")
        reconciler = IntentReconciler(use_remote_llm=False)
        await reconciler.reconcile(dag, "", "Book it for Tuesday")
        res = await reconciler.reconcile(
            dag,
            "Book it for Tuesday",
            "actually make it Thursday, and also pull billing logs",
        )
        directive = fsm.build_behavior_context(dag, res)
        assert "Do NOT repeat already spoken words" in directive
        assert "Explicitly acknowledge both the active pivot and the queued item" in directive

        # Resolving ACTIVE promotes PENDING with clear spoken transition
        promoted = dag.resolve_intent(dag.active_intents()[0].intent_id)
        segue = fsm.next_pending_transition_line(promoted)
        assert segue is not None and "pull billing logs" in segue

        conf_line = fsm.confirmation_spoken_prompt("deploy", {"environment": "production"})
        assert "approve" in conf_line.lower()
        assert len(events) >= 4
    finally:
        await bus.stop()


@pytest.mark.asyncio
async def test_dual_horizon_last_dropped_suffix_and_sorry_keep_going_resume() -> None:
    store = DualHorizonStore(recovery_ttl_sec=6.0, commit_ratio=0.5)
    rollback = RollbackEngine(store=store, jitter_compensation_ms=0.0)
    recovery = ProsodicRecoveryEngine()

    store.begin_assistant_turn("turn_sfx")
    store.append_speculative_tokens(
        [
            SpeculativeToken(idx=0, word="Checking", start_ms=0.0, end_ms=250.0),
            SpeculativeToken(idx=1, word="server", start_ms=250.0, end_ms=500.0),
            SpeculativeToken(idx=2, word="alpha", start_ms=500.0, end_ms=800.0),
            SpeculativeToken(idx=3, word="memory", start_ms=800.0, end_ms=1100.0),
        ]
    )

    await rollback.rollback_on_interrupt(played_audio_ms=420.0, apply_jitter_compensation=False, now_monotonic=100.0)
    # Dropped suffix is isolated outside committed history
    assert store.last_dropped_suffix == "alpha memory"
    committed_text = " ".join(m["content"] for m in store.to_llm_messages())
    assert "alpha" not in committed_text
    assert "memory" not in committed_text

    resumed = recovery.attempt_recovery(store, "sorry, keep going", now_monotonic=102.0)
    assert resumed == "Sure, continuing: alpha memory"


@pytest.mark.asyncio
async def test_proactive_timers_ttft_silence_and_close_cancellation() -> None:
    timers = ProactiveTimers(ttft_cue_delay_sec=0.03, silence_checkin_sec=0.04, silence_wrapup_sec=0.09)
    fired: list[str] = []

    async def on_ttft() -> None:
        fired.append("ttft")

    async def on_checkin() -> None:
        fired.append("checkin")

    async def on_wrapup() -> None:
        fired.append("wrapup")

    timers.start_ttft_watchdog("turn_1", on_ttft)
    await asyncio.sleep(0.06)
    assert fired == ["ttft"]

    # Non-stacking single-fire guard for same turn
    timers.start_ttft_watchdog("turn_1", on_ttft)
    await asyncio.sleep(0.05)
    assert fired == ["ttft"]

    timers.start_silence_watchdog(lambda: True, on_checkin, on_wrapup)
    await asyncio.sleep(0.14)
    assert fired == ["ttft", "checkin", "wrapup"]

    # Watchdogs cancel cleanly on close without firing afterward
    fired_after: list[str] = []
    timers.start_silence_watchdog(
        lambda: True,
        lambda: _append_async(fired_after, "late"),
        lambda: _append_async(fired_after, "late2"),
    )
    await timers.cancel_all()
    await asyncio.sleep(0.12)
    assert fired_after == []


async def _append_async(target: list[str], label: str) -> None:
    target.append(label)
