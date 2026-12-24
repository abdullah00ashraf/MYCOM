"""WebSocket v2 Examiner bridge for Full-Duplex-Bench v2 over /ws/call/{session_id}?protocol=v2."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import dataclass
from typing import Any

import websockets


@dataclass(frozen=True)
class FDBTurnTrace:
    turn_idx: int
    bot_states_observed: list[str]
    rollback_applied: bool
    flush_ms: float | None
    committed_text: str
    dropped_text: str
    active_intent_id: str | None
    queued_count: int


async def run_fdb_v2_examiner_session(
    ws_url: str,
    token: str,
    turns: list[dict[str, Any]],
) -> list[FDBTurnTrace]:
    """Drives a live /ws/call/{session_id}?protocol=v2 session with FDB-v2 examiner actions."""
    sep = "&" if "?" in ws_url else "?"
    full_url = f"{ws_url}{sep}protocol=v2&token={token}"
    traces: list[FDBTurnTrace] = []

    async with websockets.connect(full_url, open_timeout=30.0) as ws:
        # Drain initial handshake state (CONNECTING -> LISTENING)
        for _ in range(8):
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
            except asyncio.TimeoutError:
                break
            pkt = json.loads(raw)
            if pkt.get("event_type") == "bot.state_changed" and pkt.get("state") == "LISTENING":
                break

        await ws.send('{"type":"control.call_lifecycle","action":"start_call"}')
        # Drain greeting events until bot finishes greeting and returns to LISTENING
        greet_deadline = time.monotonic() + 8.0
        while time.monotonic() < greet_deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=max(0.1, greet_deadline - time.monotonic()))
            except asyncio.TimeoutError:
                break
            pkt = json.loads(raw)
            if pkt.get("event_type") == "bot.state_changed" and pkt.get("state") == "LISTENING":
                break

        for idx, turn in enumerate(turns):
            states: list[str] = []
            rollback_applied = False
            flush_ms: float | None = None
            committed = ""
            dropped = ""
            active_id: str | None = None
            queued_count = 0

            if "pcm_frames_b64" in turn:
                for seq, frame_b64 in enumerate(turn["pcm_frames_b64"]):
                    await ws.send(
                        f'{{"type":"audio.pcm_chunk","pcm_b64":"{frame_b64}","seq":{seq},"timestamp_ms":{int(time.time()*1000)}}}'
                    )
            if "utterance" in turn:
                await ws.send(
                    json.dumps(
                        {
                            "type": "control.user_utterance",
                            "text": turn["utterance"],
                            "is_post_pause": bool(turn.get("is_post_pause", False)),
                        }
                    )
                )

            if turn.get("barge_in_after_ms") is not None:
                await asyncio.sleep(float(turn["barge_in_after_ms"]) / 1000.0)
                await ws.send('{"type":"control.call_lifecycle","action":"manual_barge_in"}')

            deadline = time.monotonic() + float(turn.get("collect_timeout_sec", 4.0))

            while time.monotonic() < deadline:
                remaining = max(0.05, deadline - time.monotonic())
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
                except asyncio.TimeoutError:
                    break
                pkt = json.loads(raw)
                etype = pkt.get("event_type")
                if etype == "bot.state_changed":
                    st = str(pkt.get("state", ""))
                    states.append(st)
                    if st in ("LISTENING", "RECOVERING_BARGE_IN", "AWAITING_CONFIRMATION", "IDLE") and len(states) >= 2:
                        break
                elif etype == "transcript.rollback_applied":
                    rollback_applied = True
                    committed = str(pkt.get("committed_text", ""))
                    dropped = str(pkt.get("dropped_unspoken_text", ""))
                    flush_ms = float(pkt.get("flush_ms", 0.0))
                elif etype == "control.barge_in_flush":
                    flush_ms = float(pkt.get("flush_ms", 0.0))
                elif etype == "intent.dag_snapshot":
                    active_id = pkt.get("active_intent_id")
                    queued_count = int(pkt.get("queued_count", 0))

            traces.append(
                FDBTurnTrace(
                    turn_idx=idx,
                    bot_states_observed=states,
                    rollback_applied=rollback_applied,
                    flush_ms=flush_ms,
                    committed_text=committed,
                    dropped_text=dropped,
                    active_intent_id=active_id,
                    queued_count=queued_count,
                )
            )
    return traces


def encode_pcm_chunk_b64(pcm_bytes: bytes) -> str:
    return base64.b64encode(pcm_bytes).decode("ascii")
