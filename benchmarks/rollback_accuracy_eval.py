"""Evaluates Memory Rollback Alignment Accuracy (RAA) after randomized barge-ins."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass

import numpy as np

from services.agent_core.memory.dual_horizon_store import DualHorizonStore
from services.agent_core.memory.rollback_engine import RollbackEngine
from services.agent_core.synthesis.kokoro_engine import KokoroEngine
from services.agent_core.transport.audio_ring_buffer import AudioRingBuffer


@dataclass(frozen=True)
class RollbackEvalReport:
    num_trials: int
    exact_matches: int
    within_one_word_matches: int
    raa_exact_pct: float
    raa_within_one_pct: float
    mean_flush_ms: float


async def evaluate_rollback_accuracy(num_trials: int = 60, seed: int = 42) -> RollbackEvalReport:
    """Runs randomized acoustic barge-ins and measures word-level RAA against physical PCM."""
    rng = np.random.default_rng(seed)
    tts = KokoroEngine(sample_rate_hz=24000, load_pipeline=False)

    utterances = [
        "I checked server alpha and its CPU load is nominal across all eight cores right now.",
        "Deployment to production completed with zero failed readiness probes across three availability zones.",
        "Memory utilization on node beta stands at sixty four percent with eleven gigabytes available.",
        "Searching nonstop flights to Delhi for next Tuesday morning with flexible cancellation.",
        "I verified the telemetry ledger checksum and notified the quality assurance channel.",
    ]

    exact_matches = 0
    within_one_matches = 0
    flush_times: list[float] = []

    for trial in range(num_trials):
        sentence = utterances[trial % len(utterances)]
        ring = AudioRingBuffer(sample_rate_hz=24000, capacity_ms=8000, jitter_compensation_ms=45.0)
        store = DualHorizonStore(recovery_ttl_sec=6.0, commit_ratio=0.5)
        rollback = RollbackEngine(store=store, jitter_compensation_ms=45.0)

        turn_id = f"eval_{trial:03d}"
        epoch = ring.begin_turn(turn_id)
        store.begin_assistant_turn(turn_id)

        all_tokens = []
        async for chunk in tts.synthesize_stream(sentence):
            all_tokens.extend(chunk.word_alignments)
            store.append_speculative_tokens(chunk.word_alignments)
            ring.write_pcm(chunk.pcm_s16le, epoch=epoch)

        total_bytes = ring.available_bytes
        # Cut at random fraction between 15% and 85% of physical PCM stream
        cut_fraction = float(rng.uniform(0.15, 0.85))
        bytes_to_play = int(total_bytes * cut_fraction)
        bytes_to_play -= bytes_to_play % ring.bytes_per_sample
        ring.read_pcm(bytes_to_play)

        receipt = ring.flush()
        flush_times.append(receipt.flush_duration_ms)

        # Ground truth heard words based on physical PCM bytes delivered minus jitter buffer
        heard_ms = max(0.0, receipt.played_audio_ms - ring.jitter_compensation_ms)
        gt_words = [
            tok.word
            for tok in all_tokens
            if tok.start_ms + 0.5 * (tok.end_ms - tok.start_ms) <= heard_ms
        ]

        dh_state = await rollback.rollback_on_interrupt(
            played_audio_ms=receipt.played_audio_ms,
            apply_jitter_compensation=True,
        )
        committed_raw = dh_state.committed_transcript_after_rollback.replace("[INTERRUPTED_BY_USER]", "").strip()
        pred_words = [w for w in committed_raw.split() if w]

        if pred_words == gt_words:
            exact_matches += 1
        if abs(len(pred_words) - len(gt_words)) <= 1 and (
            pred_words[: min(len(pred_words), len(gt_words))] == gt_words[: min(len(pred_words), len(gt_words))]
        ):
            within_one_matches += 1

    return RollbackEvalReport(
        num_trials=num_trials,
        exact_matches=exact_matches,
        within_one_word_matches=within_one_matches,
        raa_exact_pct=round((exact_matches / num_trials) * 100.0, 2),
        raa_within_one_pct=round((within_one_matches / num_trials) * 100.0, 2),
        mean_flush_ms=round(float(np.mean(flush_times)), 4),
    )


def main() -> None:
    report = asyncio.run(evaluate_rollback_accuracy())
    print(json.dumps(report.__dict__, indent=2))


if __name__ == "__main__":
    main()
