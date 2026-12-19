"""LiveKit WebRTC session manager with AEC configuration and local WS transport parity."""

from __future__ import annotations

import asyncio
import importlib.util
import time
from dataclasses import dataclass

import structlog

from services.agent_core.config import TransportSettings
from services.agent_core.event_bus import EventBus, Plane
from services.agent_core.schemas import MediaAudioFrame
from services.agent_core.transport.audio_ring_buffer import AudioRingBuffer, FlushReceipt

logger = structlog.get_logger(__name__)

HAS_LIVEKIT = importlib.util.find_spec("livekit") is not None


@dataclass(frozen=True)
class AudioTrackConfig:
    sample_rate_hz: int = 16000
    outbound_sample_rate_hz: int = 24000
    channels: int = 1
    frame_duration_ms: int = 20
    echo_cancellation: bool = True
    noise_suppression: bool = True
    auto_gain_control: bool = True


class WebRTCSession:
    """Manages LiveKit SFU room attachment, inbound audio/video ingestion, and flushable outbound audio."""

    def __init__(
        self,
        session_id: str,
        event_bus: EventBus,
        ring_buffer: AudioRingBuffer,
        settings: TransportSettings,
        audio_config: AudioTrackConfig | None = None,
    ) -> None:
        self.session_id = session_id
        self._bus = event_bus
        self.ring_buffer = ring_buffer
        self.settings = settings
        self.audio_config = audio_config or AudioTrackConfig(
            echo_cancellation=settings.aec_enabled,
            noise_suppression=settings.noise_suppression,
            auto_gain_control=settings.auto_gain_control,
        )
        self._connected = False
        self._livekit_room = None
        self._outbound_task: asyncio.Task[None] | None = None

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def livekit_available(self) -> bool:
        return HAS_LIVEKIT

    async def connect(self, room_name: str | None = None, token: str | None = None) -> dict[str, object]:
        """Connects to LiveKit when SDK & token are provided, otherwise enters local duplex stream mode."""
        target_room = room_name or f"call-{self.session_id}"
        if HAS_LIVEKIT and token:
            from livekit import rtc  # type: ignore[import-not-found]

            room = rtc.Room()
            await room.connect(self.settings.livekit_url, token)
            self._livekit_room = room
            self._connected = True
            logger.info("livekit_room_connected", room=target_room, url=self.settings.livekit_url)
            return {"mode": "livekit_rtc", "room": target_room, "aec": self.audio_config.echo_cancellation}

        self._connected = True
        logger.info("local_duplex_transport_active", room=target_room, livekit_installed=HAS_LIVEKIT)
        return {"mode": "local_duplex_ws", "room": target_room, "aec": self.audio_config.echo_cancellation}

    async def disconnect(self) -> None:
        self._connected = False
        if self._outbound_task is not None:
            self._outbound_task.cancel()
            try:
                await self._outbound_task
            except asyncio.CancelledError:
                pass
            self._outbound_task = None
        if self._livekit_room is not None:
            await self._livekit_room.disconnect()
            self._livekit_room = None

    async def push_inbound_audio(self, pcm_s16le: bytes, timestamp_ms: int | None = None) -> None:
        """Publishes a 16kHz PCM frame onto the DATA plane."""
        ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
        frame = MediaAudioFrame(
            session_id=self.session_id,
            pcm_s16le=pcm_s16le,
            sample_rate_hz=self.audio_config.sample_rate_hz,
            timestamp_ms=ts,
        )
        await self._bus.publish(Plane.DATA, "media.audio_in", frame)

    async def flush_outbound_on_barge_in(self) -> FlushReceipt:
        """Executes immediate ring-buffer drop and notifies telemetry listeners."""
        receipt = self.ring_buffer.flush()
        await self._bus.publish_immediate(
            Plane.CONTROL,
            "control.barge_in_flush",
            {
                "event_type": "BARGE_IN_FLUSH",
                "session_id": self.session_id,
                "flush_duration_ms": receipt.flush_duration_ms,
                "dropped_audio_ms": receipt.dropped_audio_ms,
                "played_audio_ms": receipt.played_audio_ms,
                "effective_heard_ms": receipt.effective_heard_ms,
                "new_epoch": receipt.new_epoch,
            },
        )
        return receipt
