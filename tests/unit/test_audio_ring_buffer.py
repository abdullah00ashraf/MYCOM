"""Unit tests for sub-15ms O(1) AudioRingBuffer flush, wrap-around, and epoch fencing."""

from __future__ import annotations

import pytest

from services.agent_core.transport.audio_ring_buffer import AudioRingBuffer


def test_ring_buffer_circular_wrap_and_played_watermark() -> None:
    # 24 kHz mono s16le -> 48,000 bytes/sec (48 bytes/ms)
    buf = AudioRingBuffer(sample_rate_hz=24000, channels=1, capacity_ms=100, jitter_compensation_ms=45.0)
    assert buf.capacity_bytes == 4800

    epoch = buf.begin_turn("turn_wrap")
    chunk_a = b"\x01\x02" * 1800  # 3600 bytes = 75ms
    assert buf.write_pcm(chunk_a, epoch=epoch) == 3600
    assert buf.available_ms == pytest.approx(75.0)

    # Consume 50ms (2400 bytes), leaving 25ms buffered
    consumed = buf.read_pcm(2400)
    assert len(consumed) == 2400
    assert consumed == chunk_a[:2400]
    assert buf.played_audio_ms == pytest.approx(50.0)
    assert buf.effective_heard_ms == pytest.approx(5.0)  # 50 - 45 jitter

    # Write another 60ms (2880 bytes) forcing write_pos wrap-around past capacity_bytes
    chunk_b = b"\x03\x04" * 1440
    assert buf.write_pcm(chunk_b, epoch=epoch) == 2880
    assert buf.available_ms == pytest.approx(85.0)

    # Read remaining 25ms of chunk_a + 60ms of chunk_b contiguously
    remaining = buf.read_pcm(4080)
    assert remaining == chunk_a[2400:] + chunk_b
    assert buf.available_bytes == 0


def test_flush_drops_packets_under_15ms_and_fences_stale_epoch() -> None:
    buf = AudioRingBuffer(sample_rate_hz=24000, channels=1, capacity_ms=2000, jitter_compensation_ms=45.0)
    epoch_1 = buf.begin_turn("turn_01")

    pcm_1s = b"\x10\x00" * 24000  # 48,000 bytes = 1000ms
    assert buf.write_pcm(pcm_1s, epoch=epoch_1) == 48000

    # Play 200ms (9,600 bytes), leaving 800ms queued
    buf.read_pcm(9600)
    receipt = buf.flush()

    assert receipt.flush_duration_ms < 15.0
    assert buf.available_bytes == 0
    assert receipt.dropped_bytes == 38400
    assert receipt.dropped_audio_ms == pytest.approx(800.0)
    assert receipt.played_audio_ms == pytest.approx(200.0)
    assert receipt.effective_heard_ms == pytest.approx(155.0)
    assert receipt.new_epoch == epoch_1 + 1

    # Stale TTS chunk from cancelled epoch_1 MUST be dropped silently
    assert buf.write_pcm(b"\x20\x00" * 480, epoch=epoch_1) == 0
    assert buf.available_bytes == 0


def test_unaligned_pcm_raises_value_error() -> None:
    buf = AudioRingBuffer(sample_rate_hz=24000, channels=1, capacity_ms=200)
    with pytest.raises(ValueError, match="aligned"):
        buf.write_pcm(b"\x01\x02\x03")


def test_ring_buffer_overflow_backpressure_counters() -> None:
    buf = AudioRingBuffer(sample_rate_hz=24000, channels=1, capacity_ms=50)
    ep = buf.begin_turn("turn_ovf")
    # Capacity is 50ms = 2400 bytes; writing 3000 bytes must record 600 overflow bytes
    written = buf.write_pcm(b"\x01\x02" * 1500, epoch=ep)
    assert written == 2400
    assert buf.free_bytes == 0
    assert buf.overflow_events == 1
    assert buf.last_overflow_bytes == 600


def test_ring_buffer_underrun_tracking_distinguishes_active_vs_eof_drain() -> None:
    buf = AudioRingBuffer(sample_rate_hz=24000, channels=1, capacity_ms=200)
    ep = buf.begin_turn("turn_und")
    frame_20ms = b"\x01\x00" * 480  # 960 bytes = 20ms @ 24kHz mono s16le
    buf.write_pcm(frame_20ms, epoch=ep)

    # Reading full frame while expect_more=True produces 0 underruns
    out = buf.read_frame(20, expect_more=True)
    assert len(out) == 960
    assert buf.underrun_events == 0

    # Reading when empty while producer still active triggers underrun
    short = buf.read_frame(20, expect_more=True)
    assert short == b""
    assert buf.underrun_events == 1

    # End-of-turn drain (expect_more=False) does not inflate underruns
    _ = buf.read_frame(20, expect_more=False)
    assert buf.underrun_events == 1
