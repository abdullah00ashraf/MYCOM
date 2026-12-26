"""Native multimodal audio + video frame packer for Qwen2.5-Omni / MiniCPM-o path."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass

from services.agent_core.schemas import MediaVideoFrame


@dataclass(frozen=True)
class OmniTurnPacket:
    session_id: str
    audio_pcm_b64: str
    audio_sample_rate_hz: int
    video_frames_b64_jpeg: list[str]
    transcript_hint: str


class OmniFrameEncoder:
    """Packages rolling 16 kHz PCM audio and 1-2 FPS JPEG keyframes into multimodal turn packets."""

    def __init__(
        self,
        max_frames_per_turn: int = 8,
        sample_rate_hz: int = 16000,
        max_audio_sec: float = 8.0,
    ) -> None:
        self.max_frames_per_turn = max(1, max_frames_per_turn)
        self.sample_rate_hz = sample_rate_hz
        self.max_audio_bytes = max(3200, int(max(1.0, max_audio_sec) * sample_rate_hz * 2))
        self._audio_chunks = bytearray()
        self._frames: deque[str] = deque(maxlen=self.max_frames_per_turn)

    def reset(self) -> None:
        self._audio_chunks.clear()
        self._frames.clear()

    def append_audio(self, pcm_s16le: bytes) -> None:
        if pcm_s16le:
            self._audio_chunks.extend(pcm_s16le)
            if len(self._audio_chunks) > self.max_audio_bytes:
                trim = len(self._audio_chunks) - self.max_audio_bytes
                trim += trim % 2
                del self._audio_chunks[:trim]

    def append_video_frame(self, frame: MediaVideoFrame) -> None:
        if frame.jpeg_bytes:
            self._frames.append(base64.b64encode(frame.jpeg_bytes).decode("ascii"))

    def build_packet(self, session_id: str, transcript_hint: str = "") -> OmniTurnPacket:
        audio_b64 = base64.b64encode(bytes(self._audio_chunks)).decode("ascii")
        return OmniTurnPacket(
            session_id=session_id,
            audio_pcm_b64=audio_b64,
            audio_sample_rate_hz=self.sample_rate_hz,
            video_frames_b64_jpeg=list(self._frames),
            transcript_hint=transcript_hint.strip(),
        )
