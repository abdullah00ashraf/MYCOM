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
