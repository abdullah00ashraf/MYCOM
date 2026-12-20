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


def test_split_streaming_clauses_asymmetric_and_no_dangling_tails() -> None:
    from services.agent_core.synthesis.kokoro_engine import split_streaming_clauses

    text = (
        "I checked server alpha and its memory pressure stays healthy across every node right now, "
        "while background telemetry jobs continue checkpointing cleanly without any packet loss."
    )
    clauses = split_streaming_clauses(text, first_clause_max_words=5, clause_max_words=14)
    assert len(clauses) >= 3
    first_words = clauses[0].split()
    assert 3 <= len(first_words) <= 5
    # Avoid dangling conjunction "and" at 5th word -> trims to 4 words ("I checked server alpha")
    assert first_words[-1].lower() != "and"
    assert clauses[0] == "I checked server alpha"


@pytest.mark.asyncio
async def test_opener_cache_mid_opener_and_mid_clause1_splice_rollbacks() -> None:
    import asyncio
    from services.agent_core.main import CallingAgentSession
    from services.agent_core.synthesis.opener_cache import OpenerAudioCache

    # Case A: Interrupt MID-OPENER cancels dynamic Clause 1 producer cleanly with 0 leaked words
    cache = OpenerAudioCache()
    sess = CallingAgentSession(session_id="splice_mid_opener", opener_cache=cache)
    await sess.start()
    try:
        # Warm opener clip ("Sure switching now — please stand by" ~1.1s long enough to interrupt midway)
        clip = await cache.warm_single(
            sess.tts,
            key="pivot_long",
            text="Sure, switching your primary request now —",
            voice_id=sess.bot_fsm.persona.voice_id,
        )
        assert clip is not None and clip.duration_ms > 450.0

        # Slow dynamic Clause 1 synthesis by 250ms so mid-opener interrupt catches producer in flight
        orig_synth = sess.tts.synthesize_single_clause

        async def _slow_clause(clause: str, voice: str | None = None, start_word_idx: int = 0, start_offset_ms: float = 0.0):
            await asyncio.sleep(0.25)
            return await orig_synth(clause, voice=voice, start_word_idx=start_word_idx, start_offset_ms=start_offset_ms)

        sess.tts.synthesize_single_clause = _slow_clause  # type: ignore[method-assign]

        task = asyncio.create_task(
            sess._synthesize_and_stream(
                reply_text="deploying production Kubernetes containers across clusters now.",
                turn_t0_ns=0,
                dag_ms=0.0,
                ttft_ms=0.2,
                cache_hit=False,
                is_recovery=False,
                stream_delay_ms=10.0,
                opener_clip=clip,
            )
        )
        await asyncio.sleep(0.16)
        receipt, dh_state = await sess.handle_hard_barge_in()
        await asyncio.gather(task, return_exceptions=True)

        assert receipt.flush_duration_ms < 15.0
        committed = dh_state.committed_transcript_after_rollback
        assert "[INTERRUPTED_BY_USER]" in committed
        assert "Kubernetes" not in committed
        assert "containers" not in committed
        assert "clusters" not in committed
        assert len(dh_state.rolled_back_words) > 0
    finally:
        await sess.close()

    # Case B: Interrupt MID-DYNAMIC-CLAUSE-1 commits full opener + spoken Clause 1 prefix and drops suffix
    cache2 = OpenerAudioCache()
    sess2 = CallingAgentSession(session_id="splice_mid_clause1", opener_cache=cache2)
    await sess2.start()
    try:
        clip2 = await cache2.warm_single(
            sess2.tts,
            key="pivot_got_it",
            text="Got it",
            voice_id=sess2.bot_fsm.persona.voice_id,
        )
        assert clip2 is not None
        task2 = asyncio.create_task(
            sess2._synthesize_and_stream(
                reply_text="checking server alpha utilization across every availability zone today.",
                turn_t0_ns=0,
                dag_ms=0.0,
                ttft_ms=0.2,
                cache_hit=False,
                is_recovery=False,
                stream_delay_ms=10.0,
                opener_clip=clip2,
            )
        )
        # Wait long enough for opener ("Got it") + initial dynamic Clause 1 words to play
        await asyncio.sleep((clip2.duration_ms / 1000.0) * 0.55 + 0.35)
        _, dh2 = await sess2.handle_hard_barge_in()
        await asyncio.gather(task2, return_exceptions=True)

        committed2 = dh2.committed_transcript_after_rollback
        assert "Got it" in committed2
        assert "[INTERRUPTED_BY_USER]" in committed2
        assert "today." not in committed2
        assert len(dh2.rolled_back_words) > 0
    finally:
        await sess2.close()


@pytest.mark.asyncio
async def test_openvino_multiclause_producer_consumer_zero_underruns() -> None:
    from pathlib import Path
    from benchmarks.rollback_accuracy_eval import measure_multiclause_underruns
    from services.agent_core.synthesis.kokoro_engine import KokoroEngine, HAS_OPENVINO, HAS_PYKOKORO

    ov_xml = Path("c:/Producttolaunch/MYCOM/.cache/openvino_kokoro/openvino_model.xml")
    if not HAS_OPENVINO or not HAS_PYKOKORO or not ov_xml.exists():
        pytest.skip("OpenVINO Kokoro INT8 IR cache not populated")

    engine = KokoroEngine(
        sample_rate_hz=24000,
        first_clause_max_words=5,
        clause_max_words=14,
        load_pipeline=True,
        accelerator="openvino_ir",
        ov_device="auto",
    )
    try:
        # Warm 1 inference outside measured loop to eliminate first-run compile overhead
        async for _ in engine.synthesize_stream("Warmup check."):
            pass
        underruns = await measure_multiclause_underruns(engine)
        assert underruns == 0
    finally:
        engine.close()
