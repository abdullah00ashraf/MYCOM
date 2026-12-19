"""Adaptive 1-2 FPS keyframe extractor and JPEG/tensor packer for Layer 1 transport."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

from services.agent_core.schemas import MediaVideoFrame


@dataclass
class PackedKeyframe:
    timestamp_ms: int
    width: int
    height: int
    jpeg_bytes: bytes
    rgb_array: np.ndarray
    fps_mode: str


class VideoSampler:
    """Rate-limits inbound video frames to 1 FPS (idle) or 2 FPS (active speech)."""

    def __init__(
        self,
        idle_fps: int = 1,
        active_fps: int = 2,
        target_width: int = 384,
        target_height: int = 288,
        jpeg_quality: int = 80,
    ) -> None:
        self.idle_fps = max(1, idle_fps)
        self.active_fps = max(self.idle_fps, active_fps)
        self.target_width = target_width
        self.target_height = target_height
        self.jpeg_quality = jpeg_quality
        self._last_accepted_ms: int = -10_000
        self._sampled_count = 0

    @property
    def sampled_count(self) -> int:
        return self._sampled_count

    def should_sample(self, timestamp_ms: int, speech_active: bool) -> bool:
        fps = self.active_fps if speech_active else self.idle_fps
        min_interval_ms = 1000.0 / fps
        return (timestamp_ms - self._last_accepted_ms) >= min_interval_ms

    def process_frame(
        self,
        session_id: str,
        rgb_array: np.ndarray,
        timestamp_ms: int,
        speech_active: bool = False,
    ) -> MediaVideoFrame | None:
        """Accepts an HxWx3 uint8 RGB array, downsamples if needed, and packs JPEG + raw bytes."""
        if not self.should_sample(timestamp_ms, speech_active):
            return None

        if rgb_array.ndim != 3 or rgb_array.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB array, got shape {rgb_array.shape}")

        self._last_accepted_ms = timestamp_ms
        self._sampled_count += 1

        img = Image.fromarray(rgb_array.astype(np.uint8, copy=False), mode="RGB")
        if img.size != (self.target_width, self.target_height):
            img = img.resize((self.target_width, self.target_height), Image.Resampling.BILINEAR)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self.jpeg_quality, optimize=True)
        jpeg_bytes = buf.getvalue()
        resized_rgb = np.asarray(img, dtype=np.uint8)

        return MediaVideoFrame(
            session_id=session_id,
            width=self.target_width,
            height=self.target_height,
            rgb_bytes=resized_rgb.tobytes(),
            jpeg_bytes=jpeg_bytes,
            timestamp_ms=timestamp_ms,
            fps_mode="active_2fps" if speech_active else "idle_1fps",
        )
