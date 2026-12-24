"""LiveKit SDK contract tests & conditional containerized LiveKit/Redis resilience tests."""

from __future__ import annotations

import socket
import numpy as np
import pytest

from services.agent_core.config import TransportSettings
from services.agent_core.event_bus import EventBus
from services.agent_core.transport.audio_ring_buffer import AudioRingBuffer
from services.agent_core.transport.webrtc_session import HAS_LIVEKIT, WebRTCSession


def _tcp_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.6):
            return True
    except OSError:
        return False


@pytest.mark.asyncio
async def test_livekit_sdk_token_and_audio_source_contract() -> None:
    assert HAS_LIVEKIT is True
    from livekit import api as lk_api  # type: ignore[import-not-found]
    from livekit import rtc  # type: ignore[import-not-found]

    tok = (
        lk_api.AccessToken("devkey", "secret_replace_in_prod")
        .with_identity("agent-test")
        .with_grants(lk_api.VideoGrants(room_join=True, room="mycom-contract-room"))
        .to_jwt()
    )
    assert isinstance(tok, str) and tok.count(".") == 2

    bus = EventBus()
    ring = AudioRingBuffer(sample_rate_hz=24000, capacity_ms=4000)
    session = WebRTCSession("lk_unit_01", bus, ring, TransportSettings())
    src = rtc.AudioSource(24000, 1)
    frame = rtc.AudioFrame(
        data=np.zeros(480, dtype=np.int16).tobytes(),
        sample_rate=24000,
        num_channels=1,
        samples_per_channel=480,
    )
    await src.capture_frame(frame)
    src.clear_queue()
    rcp = await session.flush_outbound_on_barge_in()
    assert rcp.flush_duration_ms < 15.0
    await bus.stop()


@pytest.mark.asyncio
async def test_livekit_and_redis_containers_end_to_end_when_up() -> None:
    if not (_tcp_open("127.0.0.1", 7880) and _tcp_open("127.0.0.1", 6379)):
        pytest.skip("Containerized LiveKit (:7880) and Redis (:6379) not running locally")

    from benchmarks.livekit_redis_resilience_eval import run_resilience_eval

    res = await run_resilience_eval(keep_up=True)
    assert res["status"] == "PASS"
    assert res["redis_dag_rehydrated_with_pii_redaction"] is True
