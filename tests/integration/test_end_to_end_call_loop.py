"""End-to-end integration tests simulating WebRTC PCM streaming, barge-in, pause prefetch, and WS."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
from fastapi.testclient import TestClient

from services.agent_core.main import CallingAgentSession, app
from services.agent_core.perception.base_asr import LocalAgreementBuffer
from services.agent_core.schemas import (
    ActionDirective,
    AgentSpeechState,
    GenerationState,
    IntentStatus,
    TurnClassification,
)


def _speech_frame_20ms(freq_hz: float = 180.0, amp: float = 0.25, sr: int = 16000) -> bytes:
    t = np.arange(int(sr * 0.02), dtype=np.float32) / sr
    wave = np.sin(2.0 * np.pi * freq_hz * t) * amp
    return np.clip(wave * 32767.0, -32768.0, 32767.0).astype(np.int16).tobytes()


@pytest.mark.asyncio
async def test_full_duplex_barge_in_flushes_ring_buffer_and_recovers() -> None:
    session = CallingAgentSession(session_id="int_call_01")
    await session.start()
    telemetry_events = []
    session.bus.subscribe("telemetry.dual_horizon", telemetry_events.append)

    try:
        # 1. Start background agent speech streaming real Kokoro PCM through AudioRingBuffer
        await session.process_user_utterance(
            "Check server alpha",
            stream_delay_ms=12.0,
            background_tts=True,
        )
        # Allow a couple of chunks to stream and start playing
        await asyncio.sleep(0.08)
        assert session.agent_state == AgentSpeechState.SPEAKING

        # 2. Simulate backchannel "uh-huh" while agent is speaking -> MUST NOT interrupt
        bc = await session.ingest_audio_frame(_speech_frame_20ms(amp=0.10), transcript_hint="uh-huh")
        if bc is not None:
            assert bc.classification == TurnClassification.BACKCHANNEL
            assert bc.action_directive == ActionDirective.CONTINUE_AGENT_PLAYBACK
        assert session.agent_state == AgentSpeechState.SPEAKING

        # 3. Inject HARD_BARGE_IN ("wait stop") -> immediate <15ms flush & word rollback
        barge = await session.ingest_audio_frame(_speech_frame_20ms(amp=0.45), transcript_hint="wait stop")
        assert barge is not None
        assert barge.classification == TurnClassification.HARD_BARGE_IN
        assert session.ring_buffer.available_bytes == 0
        assert session.ring_buffer.last_flush_duration_ms < 15.0
        assert session.agent_state == AgentSpeechState.LISTENING

        dh_snap = session.store.snapshot()
        assert dh_snap.generation_state == GenerationState.INTERRUPTED
        assert "[INTERRUPTED_BY_USER]" in dh_snap.committed_transcript_after_rollback

        # 4. Caller says "sorry, go ahead" -> resumes discarded tail from recovery_cache
        if dh_snap.recovery_available:
            rec_state = await session.process_user_utterance("oh sorry, go ahead")
            assert rec_state.generation_state == GenerationState.RECOVERED
            assert len(telemetry_events) >= 1
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_pause_prefetch_cache_hit_and_post_pause_supersede() -> None:
    session = CallingAgentSession(session_id="int_prefetch_02")
    await session.start()

    try:
        # Thinking pause triggers speculative prefetch for server A
        await session.reconciler.reconcile(session.dag, "", "Check server A")
        await session.speculative.start_prefetch(session.store, session.dag, "Check server A")
        await asyncio.sleep(0.03)
        assert session.speculative.has_active_draft is True

        # Case 1: Clean END_OF_TURN matching prefetch -> Speculative Cache HIT
        await session.process_user_utterance("Check server A")
        assert session._last_latency.speculative_cache_hit is True
        assert session._last_latency.total_turnaround_ms <= 300.0

        # Case 2: Pause prefetch on "Deploy to staging" then caller pivots to prod -> Cache miss & SUPERSEDE
        session._pre_pause_partial = "Deploy to staging"
        await session.reconciler.reconcile(session.dag, "", "Deploy to staging")
        await session.speculative.start_prefetch(session.store, session.dag, "Deploy to staging")
        await asyncio.sleep(0.02)

        final_state = await session.process_user_utterance(
            "actually push straight to prod, and also notify the QA channel",
            is_post_pause_continuation=True,
        )
        assert session._last_latency.speculative_cache_hit is False
        assert "production" in final_state.committed_transcript_after_rollback.lower()
        nodes = session.dag.snapshot().nodes
        assert any(n.status == IntentStatus.SUPERSEDED for n in nodes)
        assert any(n.entities.get("channel") == "qa" for n in nodes)
    finally:
        await session.close()


def test_local_agreement_2_stabilization() -> None:
    buf = LocalAgreementBuffer(k=2)
    u1 = buf.push_hypothesis("check server alpha now")
    assert u1.committed_text == ""
    u2 = buf.push_hypothesis("check server beta later")
    assert u2.committed_text == "check server"
    assert u2.hypothesis_text == "beta later"
    u3 = buf.push_hypothesis("check server beta", is_final=True)
    assert u3.committed_text == "check server beta"
    assert u3.is_final is True


def test_fastapi_health_and_websocket_telemetry_stream() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    with client.websocket_connect("/ws/call/ws_test_01") as ws:
        # Initial hydration emits DAG and DualHorizon snapshots
        msg1 = ws.receive_json()
        msg2 = ws.receive_json()
        assert {msg1["event_type"], msg2["event_type"]} == {"INTENT_DAG_UPDATE", "DUAL_HORIZON_STATE"}

        # Trigger live Kokoro -> RingBuffer -> Hard Barge-In over WebSocket
        ws.send_json({"type": "simulate_barge_in", "played_ms": 1100.0})
        seen_types = set()
        for _ in range(4):
            pkt = ws.receive_json()
            seen_types.add(pkt["event_type"])
            if "BARGE_IN_FLUSH" in seen_types and "DUAL_HORIZON_STATE" in seen_types:
                break
        assert "BARGE_IN_FLUSH" in seen_types
        assert "DUAL_HORIZON_STATE" in seen_types
