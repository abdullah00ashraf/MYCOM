"""Unit tests for Dual-Horizon word-level RollbackEngine and 6s Prosodic Recovery."""

from __future__ import annotations

import pytest

from services.agent_core.memory.dual_horizon_store import DualHorizonStore
from services.agent_core.memory.rollback_engine import RollbackEngine
from services.agent_core.schemas import GenerationState, SpeculativeToken
from services.agent_core.synthesis.prosodic_recovery import ProsodicRecoveryEngine


def _sample_tokens() -> list[SpeculativeToken]:
    # Matches Section 4.2 blueprint example timestamps
    return [
        SpeculativeToken(idx=0, word="I", start_ms=0.0, end_ms=110.0),         # mid = 55
        SpeculativeToken(idx=1, word="checked", start_ms=110.0, end_ms=420.0), # mid = 265
        SpeculativeToken(idx=2, word="server", start_ms=420.0, end_ms=790.0),  # mid = 605
        SpeculativeToken(idx=3, word="alpha", start_ms=790.0, end_ms=1250.0),  # mid = 1020
        SpeculativeToken(idx=4, word="and", start_ms=1250.0, end_ms=1480.0),   # mid = 1365
        SpeculativeToken(idx=5, word="its", start_ms=1480.0, end_ms=1690.0),   # mid = 1585
        SpeculativeToken(idx=6, word="CPU", start_ms=1690.0, end_ms=2050.0),   # mid = 1870
    ]


@pytest.mark.asyncio
async def test_50_percent_midpoint_boundary_commits_exact_heard_words() -> None:
    store = DualHorizonStore(recovery_ttl_sec=6.0, commit_ratio=0.5)
    rollback = RollbackEngine(store=store, jitter_compensation_ms=45.0)
    store.begin_assistant_turn("turn_8841")
    store.append_speculative_tokens(_sample_tokens())

    # 1364ms effective (1409ms played - 45ms jitter) -> "alpha" (mid=1020) commits, "and" (mid=1365) rolls back
    state = await rollback.rollback_on_interrupt(
        played_audio_ms=1409.0,
        apply_jitter_compensation=True,
        now_monotonic=100.0,
    )

    assert state.generation_state == GenerationState.INTERRUPTED
    assert state.committed_transcript_after_rollback == "I checked server alpha [INTERRUPTED_BY_USER]"
    assert state.rolled_back_words == ["and", "its", "CPU"]
    assert state.recovery_available is True
    assert [t.committed for t in state.speculative_tokens] == [True, True, True, True, False, False, False]


@pytest.mark.asyncio
async def test_exact_50_percent_midpoint_inclusive_boundary() -> None:
    store = DualHorizonStore(recovery_ttl_sec=6.0, commit_ratio=0.5)
    rollback = RollbackEngine(store=store, jitter_compensation_ms=0.0)
    store.begin_assistant_turn("turn_edge")
    store.append_speculative_tokens(_sample_tokens())

    # Exactly 1365.0ms == midpoint of "and" (1250 + 0.5*(1480-1250) = 1365) -> inclusive commit
    state = await rollback.rollback_on_interrupt(
        played_audio_ms=1365.0,
        apply_jitter_compensation=False,
        now_monotonic=50.0,
    )
    assert state.committed_transcript_after_rollback == "I checked server alpha and [INTERRUPTED_BY_USER]"
    assert state.rolled_back_words == ["its", "CPU"]


@pytest.mark.asyncio
async def test_immediate_zero_ms_barge_in_rolls_back_all_words() -> None:
    store = DualHorizonStore(recovery_ttl_sec=6.0, commit_ratio=0.5)
    rollback = RollbackEngine(store=store, jitter_compensation_ms=45.0)
    store.begin_assistant_turn("turn_zero")
    store.append_speculative_tokens(_sample_tokens())

    state = await rollback.rollback_on_interrupt(played_audio_ms=20.0, apply_jitter_compensation=True)
    assert state.committed_transcript_after_rollback == "[INTERRUPTED_BY_USER]"
    assert state.rolled_back_words == ["I", "checked", "server", "alpha", "and", "its", "CPU"]


@pytest.mark.asyncio
async def test_recovery_cache_resumes_within_6s_and_expires_after_6s() -> None:
    store = DualHorizonStore(recovery_ttl_sec=6.0, commit_ratio=0.5)
    rollback = RollbackEngine(store=store, jitter_compensation_ms=0.0)
    recovery = ProsodicRecoveryEngine()

    store.begin_assistant_turn("turn_rec_hit")
    store.append_speculative_tokens(_sample_tokens())
    await rollback.rollback_on_interrupt(played_audio_ms=1050.0, apply_jitter_compensation=False, now_monotonic=200.0)

    # Caller apologizes 3.5s later (< 6.0s TTL) -> resumes seamlessly from "and"
    resumed = recovery.attempt_recovery(store, "oh sorry, go ahead", now_monotonic=203.5)
    assert resumed == "Sure, continuing: and its CPU"
    assert store.pop_recovery_if_valid(now_monotonic=203.6) == []

    # Second scenario: expires after 6.1s
    store.begin_assistant_turn("turn_rec_exp")
    store.append_speculative_tokens(_sample_tokens())
    await rollback.rollback_on_interrupt(played_audio_ms=1050.0, apply_jitter_compensation=False, now_monotonic=300.0)
    expired = recovery.attempt_recovery(store, "go ahead", now_monotonic=306.1)
    assert expired is None


def test_kokoro_token_timestamp_extraction_and_rms_valley_alignment() -> None:
    from types import SimpleNamespace
    import numpy as np
    from services.agent_core.synthesis.kokoro_engine import KokoroEngine

    engine = KokoroEngine(sample_rate_hz=24000, load_pipeline=False)

    # 1. Verify _synth_kokoro extracts native KPipeline result.tokens start_ts/end_ts directly
    wav = np.concatenate([
        np.ones(4800, dtype=np.float32) * 0.2,
        np.zeros(2400, dtype=np.float32),
        np.ones(7200, dtype=np.float32) * 0.2,
    ])
    fake_tokens = [
        SimpleNamespace(text="Check", start_ts=0.0, end_ts=0.20),
        SimpleNamespace(text="alpha", start_ts=0.30, end_ts=0.60),
    ]
    engine._pipeline = lambda clause, voice=None: [SimpleNamespace(audio=wav, tokens=fake_tokens)]
    _, aligned_toks, end_ms = engine._synth_kokoro("Check alpha", ["Check", "alpha"], 0, 0.0)
    assert aligned_toks[0].start_ms == 0.0
    assert aligned_toks[0].end_ms == 200.0
    assert aligned_toks[1].start_ms == 300.0
    assert aligned_toks[1].end_ms == 600.0
    assert end_ms == 600.0

    # 2. Verify RMS-valley acoustic alignment fallback snaps boundaries to low-energy gap
    engine._pipeline = lambda clause, voice=None: [SimpleNamespace(audio=wav, tokens=None)]
    _, aligned_acoustic, _ = engine._synth_kokoro("Check alpha", ["Check", "alpha"], 0, 0.0)
    assert aligned_acoustic[0].end_ms < aligned_acoustic[1].end_ms
    assert 150.0 <= aligned_acoustic[0].end_ms <= 330.0


@pytest.mark.asyncio
async def test_real_pykokoro_neural_word_timings_and_rollback() -> None:
    from pathlib import Path
    from services.agent_core.synthesis.kokoro_engine import KokoroEngine, HAS_PYKOKORO
    from services.agent_core.transport.audio_ring_buffer import AudioRingBuffer

    cache_dir = Path("c:/Producttolaunch/MYCOM/.cache/pykokoro")
    if not HAS_PYKOKORO or not cache_dir.exists():
        pytest.skip("pykokoro local cache not populated")

    engine = KokoroEngine(sample_rate_hz=24000, load_pipeline=True, cache_dir=cache_dir)
    assert engine.pipeline_loaded is True
    try:
        ring = AudioRingBuffer(sample_rate_hz=24000, capacity_ms=8000, jitter_compensation_ms=45.0)
        store = DualHorizonStore(recovery_ttl_sec=6.0, commit_ratio=0.5)
        rollback = RollbackEngine(store=store, jitter_compensation_ms=45.0)

        epoch = ring.begin_turn("real_kokoro_01")
        store.begin_assistant_turn("real_kokoro_01")
        sentence = "I checked server alpha and its CPU utilization looks steady now."
        tokens = []
        async for chunk in engine.synthesize_stream(sentence):
            tokens.extend(chunk.word_alignments)
            store.append_speculative_tokens(chunk.word_alignments)
            ring.write_pcm(chunk.pcm_s16le, epoch=epoch)

        assert len(tokens) == len(sentence.split())
        assert all(tok.end_ms > tok.start_ms for tok in tokens)
        assert tokens == sorted(tokens, key=lambda t: t.start_ms)

        cut_bytes = int(ring.available_bytes * 0.50)
        cut_bytes -= cut_bytes % ring.bytes_per_sample
        ring.read_pcm(cut_bytes)
        receipt = ring.flush()

        heard_ms = max(0.0, receipt.played_audio_ms - ring.jitter_compensation_ms)
        gt_words = [
            tok.word for tok in tokens if tok.start_ms + 0.5 * (tok.end_ms - tok.start_ms) <= heard_ms
        ]
        state = await rollback.rollback_on_interrupt(played_audio_ms=receipt.played_audio_ms, apply_jitter_compensation=True)
        pred_words = state.committed_transcript_after_rollback.replace("[INTERRUPTED_BY_USER]", "").split()
        assert pred_words == gt_words
        assert len(pred_words) > 0
        assert len(state.rolled_back_words) > 0
        assert state.rolled_back_words[-1] not in pred_words
    finally:
        engine.close()


@pytest.mark.asyncio
async def test_openvino_kokoro_pred_dur_alignment_and_rollback() -> None:
    from pathlib import Path
    from services.agent_core.synthesis.kokoro_engine import KokoroEngine, HAS_OPENVINO, HAS_PYKOKORO
    from services.agent_core.transport.audio_ring_buffer import AudioRingBuffer

    ov_xml = Path("c:/Producttolaunch/MYCOM/.cache/openvino_kokoro/openvino_model.xml")
    if not HAS_OPENVINO or not HAS_PYKOKORO or not ov_xml.exists():
        pytest.skip("OpenVINO Kokoro INT8 IR cache not populated")

    engine = KokoroEngine(sample_rate_hz=24000, load_pipeline=True, accelerator="openvino_ir")
    assert engine.backend_name == "openvino_ir"
    assert engine.pipeline_loaded is True
    try:
        ring = AudioRingBuffer(sample_rate_hz=24000, capacity_ms=8000, jitter_compensation_ms=45.0)
        store = DualHorizonStore(recovery_ttl_sec=6.0, commit_ratio=0.5)
        rollback = RollbackEngine(store=store, jitter_compensation_ms=45.0)

        epoch = ring.begin_turn("ov_kokoro_01")
        store.begin_assistant_turn("ov_kokoro_01")
        sentence = "Deployment passed across all availability zones."
        tokens = []
        async for chunk in engine.synthesize_stream(sentence):
            tokens.extend(chunk.word_alignments)
            store.append_speculative_tokens(chunk.word_alignments)
            ring.write_pcm(chunk.pcm_s16le, epoch=epoch)

        assert engine.last_rtf > 0.0
        assert len(tokens) == len(sentence.split())
        assert all(tok.end_ms > tok.start_ms for tok in tokens)
        assert tokens == sorted(tokens, key=lambda t: t.start_ms)

        cut_bytes = int(ring.available_bytes * 0.45)
        cut_bytes -= cut_bytes % ring.bytes_per_sample
        ring.read_pcm(cut_bytes)
        receipt = ring.flush()

        heard_ms = max(0.0, receipt.played_audio_ms - ring.jitter_compensation_ms)
        gt_words = [
            tok.word for tok in tokens if tok.start_ms + 0.5 * (tok.end_ms - tok.start_ms) <= heard_ms
        ]
        state = await rollback.rollback_on_interrupt(
            played_audio_ms=receipt.played_audio_ms,
            apply_jitter_compensation=True,
        )
        pred_words = state.committed_transcript_after_rollback.replace("[INTERRUPTED_BY_USER]", "").split()
        assert pred_words == gt_words
        assert len(state.rolled_back_words) > 0
    finally:
        engine.close()
