"""Sub-15ms O(1) flushable outbound PCM ring buffer with generation-epoch fencing."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class FlushReceipt:
    """Telemetry captured atomically on HARD_BARGE_IN flush."""

    flush_duration_ms: float
    dropped_bytes: int
    dropped_audio_ms: float
    played_audio_ms: float
    effective_heard_ms: float
    previous_epoch: int
    new_epoch: int


class AudioRingBuffer:
    """Fixed-capacity circular PCM s16le buffer supporting O(1) interrupt flush.

    Invariant:
      - `flush()` drops all queued unplayed PCM bytes in O(1) by advancing `read_pos = write_pos`
        and incrementing `epoch`, immediately fencing off stale async TTS writes.
      - Tracks exact `played_samples` dispatched to the WebRTC outbound track, enabling
        jitter-compensated `effective_heard_ms` calculation for Dual-Horizon Rollback.
    """

    def __init__(
        self,
        sample_rate_hz: int = 24000,
        channels: int = 1,
        capacity_ms: int = 4000,
        jitter_compensation_ms: float = 45.0,
    ) -> None:
        if sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        if channels not in (1, 2):
            raise ValueError("channels must be 1 or 2")
        if capacity_ms <= 0:
            raise ValueError("capacity_ms must be positive")

        self.sample_rate_hz = sample_rate_hz
        self.channels = channels
        self.bytes_per_sample = 2 * channels
        self.jitter_compensation_ms = max(0.0, jitter_compensation_ms)

        capacity_samples = int((sample_rate_hz * capacity_ms) / 1000.0)
        self.capacity_bytes = capacity_samples * self.bytes_per_sample
        self._buf = bytearray(self.capacity_bytes)
        self._view = memoryview(self._buf)

        self._lock = threading.Lock()
        self._read_pos = 0
        self._write_pos = 0
        self._available_bytes = 0
        self._epoch = 1
        self._active_turn_id: str | None = None

        self._turn_written_bytes = 0
        self._turn_played_bytes = 0
        self._turn_flushed_bytes = 0
        self._turn_start_ns: int | None = None
        self._last_flush_duration_ms = 0.0
        self._overflow_events = 0
        self._last_overflow_bytes = 0
        self._underrun_events = 0

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    @property
    def available_bytes(self) -> int:
        with self._lock:
            return self._available_bytes

    @property
    def free_bytes(self) -> int:
        with self._lock:
            return self.capacity_bytes - self._available_bytes

    @property
    def overflow_events(self) -> int:
        with self._lock:
            return self._overflow_events

    @property
    def underrun_events(self) -> int:
        with self._lock:
            return self._underrun_events

    @property
    def last_overflow_bytes(self) -> int:
        with self._lock:
            return self._last_overflow_bytes

    @property
    def available_ms(self) -> float:
        return self._bytes_to_ms(self.available_bytes)

    @property
    def played_audio_ms(self) -> float:
        with self._lock:
            return self._bytes_to_ms(self._turn_played_bytes)

    @property
    def effective_heard_ms(self) -> float:
        with self._lock:
            played = self._bytes_to_ms(self._turn_played_bytes)
            return max(0.0, played - self.jitter_compensation_ms)

    @property
    def last_flush_duration_ms(self) -> float:
        with self._lock:
            return self._last_flush_duration_ms

    def begin_turn(self, turn_id: str) -> int:
        """Starts a new outbound audio turn, resetting turn counters and returning the valid epoch."""
        with self._lock:
            self._read_pos = 0
            self._write_pos = 0
            self._available_bytes = 0
            self._epoch += 1
            self._active_turn_id = turn_id
            self._turn_written_bytes = 0
            self._turn_played_bytes = 0
            self._turn_flushed_bytes = 0
            self._underrun_events = 0
            self._turn_start_ns = time.perf_counter_ns()
            return self._epoch

    def write_pcm(self, pcm_bytes: bytes, epoch: int | None = None) -> int:
        """Writes PCM s16le bytes into the ring buffer if the epoch matches.

        Returns number of bytes written (0 if stale epoch).
        Raises ValueError on unaligned PCM byte length.
        """
        if not pcm_bytes:
            return 0
        if len(pcm_bytes) % self.bytes_per_sample != 0:
            raise ValueError(
                f"PCM chunk size {len(pcm_bytes)} is not aligned to {self.bytes_per_sample}-byte frames"
            )

        with self._lock:
            if epoch is not None and epoch != self._epoch:
                # Reject stale frames emitted by a cancelled TTS task
                return 0

            free_bytes = self.capacity_bytes - self._available_bytes
            if len(pcm_bytes) > free_bytes:
                self._overflow_events += 1
                self._last_overflow_bytes = len(pcm_bytes) - free_bytes
            to_write = min(len(pcm_bytes), free_bytes)
            if to_write <= 0:
                return 0

            # Trim to frame alignment
            to_write -= to_write % self.bytes_per_sample
            first_part = min(to_write, self.capacity_bytes - self._write_pos)
            self._view[self._write_pos : self._write_pos + first_part] = pcm_bytes[:first_part]
            second_part = to_write - first_part
            if second_part > 0:
                self._view[0:second_part] = pcm_bytes[first_part:to_write]

            self._write_pos = (self._write_pos + to_write) % self.capacity_bytes
            self._available_bytes += to_write
            self._turn_written_bytes += to_write
            return to_write

    def read_pcm(self, num_bytes: int) -> bytes:
        """Consumes up to `num_bytes` from the ring buffer and advances the played watermark."""
        if num_bytes <= 0:
            return b""

        with self._lock:
            to_read = min(num_bytes, self._available_bytes)
            to_read -= to_read % self.bytes_per_sample
            if to_read <= 0:
                return b""

            first_part = min(to_read, self.capacity_bytes - self._read_pos)
            out = bytearray(to_read)
            out[:first_part] = self._view[self._read_pos : self._read_pos + first_part]
            second_part = to_read - first_part
            if second_part > 0:
                out[first_part:] = self._view[0:second_part]

            self._read_pos = (self._read_pos + to_read) % self.capacity_bytes
            self._available_bytes -= to_read
            self._turn_played_bytes += to_read
            return bytes(out)

    def read_frame(self, frame_duration_ms: int = 20, expect_more: bool = False) -> bytes:
        """Reads one frame_duration_ms slice; counts an underrun if short while producer is active."""
        target_bytes = int((self.sample_rate_hz * frame_duration_ms) / 1000.0) * self.bytes_per_sample
        data = self.read_pcm(target_bytes)
        if expect_more and len(data) < target_bytes:
            with self._lock:
                self._underrun_events += 1
        return data

    def flush(self) -> FlushReceipt:
        """Atomically drops all unplayed buffered packets in O(1) and bumps generation epoch."""
        t0 = time.perf_counter_ns()
        with self._lock:
            dropped_bytes = self._available_bytes
            dropped_ms = self._bytes_to_ms(dropped_bytes)
            played_ms = self._bytes_to_ms(self._turn_played_bytes)
            effective_heard_ms = max(0.0, played_ms - self.jitter_compensation_ms)

            self._read_pos = self._write_pos
            self._available_bytes = 0
            self._turn_flushed_bytes += dropped_bytes
            prev_epoch = self._epoch
            self._epoch += 1

            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            self._last_flush_duration_ms = elapsed_ms

            return FlushReceipt(
                flush_duration_ms=elapsed_ms,
                dropped_bytes=dropped_bytes,
                dropped_audio_ms=dropped_ms,
                played_audio_ms=played_ms,
                effective_heard_ms=effective_heard_ms,
                previous_epoch=prev_epoch,
                new_epoch=self._epoch,
            )

    def _bytes_to_ms(self, byte_count: int) -> float:
        samples = byte_count / self.bytes_per_sample
        return (samples / self.sample_rate_hz) * 1000.0
