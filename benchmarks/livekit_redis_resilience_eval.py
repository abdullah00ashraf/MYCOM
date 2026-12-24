"""Containerized LiveKit v1.8.0 SFU + Redis 7.4 resilience benchmark & verifier."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any
from urllib.request import urlopen

from services.agent_core.config import TransportSettings
from services.agent_core.event_bus import EventBus, Plane
from services.agent_core.memory.intent_dag import IntentDAGManager
from services.agent_core.memory.redis_checkpoint import RedisCheckpointStore
from services.agent_core.transport.audio_ring_buffer import AudioRingBuffer
from services.agent_core.transport.webrtc_session import WebRTCSession

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMPOSE_FILE = PROJECT_ROOT / "infra" / "docker-compose.yml"
REPORT_PATH = PROJECT_ROOT / "benchmarks" / "reports" / "livekit_redis_resilience.json"


def _docker_running() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        res = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


async def _wait_for_services(timeout_sec: float = 45.0) -> tuple[bool, str]:
    import redis.asyncio as aioredis

    deadline = time.monotonic() + timeout_sec
    redis_ok = False
    livekit_ok = False
    while time.monotonic() < deadline:
        if not redis_ok:
            try:
                client = aioredis.from_url("redis://127.0.0.1:6379/0", socket_connect_timeout=1.0)
                await client.ping()
                await client.aclose()
                redis_ok = True
            except Exception:
                redis_ok = False

        if not livekit_ok:
            try:
                with urlopen("http://127.0.0.1:7880", timeout=1.0) as resp:  # noqa: S310
                    if resp.status < 500:
                        livekit_ok = True
            except Exception:
                livekit_ok = False

        if redis_ok and livekit_ok:
            return True, "ready"
        await asyncio.sleep(1.0)

    return False, f"Timed out waiting for services (redis_ok={redis_ok}, livekit_ok={livekit_ok})"


async def run_resilience_eval(keep_up: bool = False) -> dict[str, Any]:
    if not _docker_running():
        result = {
            "status": "BLOCKED_ENV",
            "reason": "Docker daemon is not running; containerized LiveKit + Redis check deferred.",
            "livekit_sdk_installed": importlib.util.find_spec("livekit") is not None,
            "livekit_api_installed": importlib.util.find_spec("livekit.api") is not None,
        }
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    if importlib.util.find_spec("livekit") is None or importlib.util.find_spec("livekit.api") is None:
        return {
            "status": "BLOCKED_ENV",
            "reason": "livekit / livekit-api packages not installed in active venv.",
        }

    up_proc = subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE_FILE), "up", "-d", "redis", "livekit"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if up_proc.returncode != 0:
        err_text = (up_proc.stderr or up_proc.stdout or "").strip()
        err_lower = err_text.lower()
        env_blocked = (
            not _docker_running()
            or "dockerdesktoplinuxengine" in err_lower
            or "pipe" in err_lower
            or "pull" in err_lower
            or "timeout" in err_lower
            or "tls" in err_lower
            or "connection" in err_lower
        )
        out = {
            "status": "BLOCKED_ENV" if env_blocked else "FAIL",
            "reason": f"docker compose up aborted: {err_text[:400]}",
            "livekit_sdk_installed": importlib.util.find_spec("livekit") is not None,
            "livekit_api_installed": importlib.util.find_spec("livekit.api") is not None,
        }
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    try:
        ready, detail = await _wait_for_services(timeout_sec=45.0)
        if not ready:
            return {"status": "FAIL", "reason": detail}

        from livekit import api as lk_api  # type: ignore[import-not-found]
        from livekit import rtc  # type: ignore[import-not-found]

        room_name = f"mycom-resilience-{int(time.time())}"
        agent_tok = (
            lk_api.AccessToken("devkey", "secret_replace_in_prod")
            .with_identity("mycom-agent")
            .with_grants(lk_api.VideoGrants(room_join=True, room=room_name))
            .to_jwt()
        )
        caller_tok = (
            lk_api.AccessToken("devkey", "secret_replace_in_prod")
            .with_identity("mycom-caller")
            .with_grants(lk_api.VideoGrants(room_join=True, room=room_name))
            .to_jwt()
        )

        bus = EventBus()
        ring = AudioRingBuffer(sample_rate_hz=24000, capacity_ms=4000)
        webrtc = WebRTCSession(
            session_id="resilience_01",
            event_bus=bus,
            ring_buffer=ring,
            settings=TransportSettings(livekit_url="ws://127.0.0.1:7880"),
        )
        caller_room = rtc.Room()
        try:
            conn_info = await webrtc.connect(room_name=room_name, token=agent_tok)
            await caller_room.connect("ws://127.0.0.1:7880", caller_tok)
            epoch = ring.begin_turn("lk_turn_1")
            pcm_20ms = (b"\x10\x00" * 480)
            await webrtc.send_outbound_pcm(pcm_20ms, turn_id="lk_turn_1", epoch=epoch, is_final=False)
            receipt = await webrtc.flush_outbound_on_barge_in()
        finally:
            await caller_room.disconnect()
            await webrtc.disconnect()
            await bus.stop()

        writer = RedisCheckpointStore(redis_url="redis://127.0.0.1:6379/0", enable_remote=True)
        reader = RedisCheckpointStore(redis_url="redis://127.0.0.1:6379/0", enable_remote=True)
        try:
            w_ok = await writer.connect()
            r_ok = await reader.connect()
            dag = IntentDAGManager(session_id="redis_res_01")
            dag.add_intent(
                "Email alice@example.com with SSN 123-45-6789 on node_alpha",
                entities={"target_node": "node_alpha", "email": "alice@example.com"},
            )
            await writer.save_dag(dag.snapshot())
            loaded = await reader.load_dag("redis_res_01")
        finally:
            await writer.close()
            await reader.close()

        pii_clean = bool(
            loaded is not None
            and "alice@example.com" not in loaded.nodes[0].utterance_span
            and "123-45-6789" not in loaded.nodes[0].utterance_span
            and "[REDACTED_EMAIL]" in loaded.nodes[0].utterance_span
        )
        result = {
            "status": "PASS" if (conn_info.get("mode") == "livekit_rtc" and w_ok and r_ok and pii_clean) else "FAIL",
            "livekit_mode": conn_info.get("mode"),
            "livekit_flush_ms": round(receipt.flush_duration_ms, 4),
            "redis_connected": bool(w_ok and r_ok),
            "redis_dag_rehydrated_with_pii_redaction": pii_clean,
        }
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    finally:
        if not keep_up:
            subprocess.run(
                ["docker", "compose", "-f", str(COMPOSE_FILE), "down"],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                check=False,
                timeout=60,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify LiveKit SFU & Redis containers cleanly.")
    parser.add_argument("--keep-up", action="store_true")
    parser.add_argument("--fail-if-blocked", action="store_true")
    args = parser.parse_args()
    out = asyncio.run(run_resilience_eval(keep_up=args.keep_up))
    print(json.dumps(out, indent=2))
    if out["status"] == "FAIL" or (args.fail_if_blocked and out["status"] == "BLOCKED_ENV"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
