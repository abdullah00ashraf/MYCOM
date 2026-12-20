"""Evaluates Memory Rollback Alignment Accuracy (RAA), RTF, and TTFA after randomized barge-ins."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import dataclass

import numpy as np

from services.agent_core.memory.dual_horizon_store import DualHorizonStore
from services.agent_core.memory.rollback_engine import RollbackEngine
from services.agent_core.synthesis.kokoro_engine import KokoroEngine
from services.agent_core.transport.audio_ring_buffer import AudioRingBuffer


@dataclass(frozen=True)
class RollbackEvalReport:
    backend: str
    num_trials: int
    exact_matches: int
    within_one_word_matches: int
    raa_exact_pct: float
    raa_within_one_pct: float
    mean_flush_ms: float
    realtime_multiple: float
    ttfa_p50_ms: float
    ttfa_p95_ms: float


async def evaluate_rollback_accuracy(
    num_trials: int = 60,
    seed: int = 42,
    load_pipeline: bool = False,
    accelerator: str = "auto",
) -> RollbackEvalReport:
    """Runs randomized acoustic barge-ins and measures word-level RAA, RTF, and clause TTFA."""
    rng = np.random.default_rng(seed)
    tts = KokoroEngine(
        sample_rate_hz=24000,
        load_pipeline=load_pipeline,
        accelerator=accelerator,
    )

    utterances = [
        "I checked server alpha and its CPU load is nominal across all eight cores right now.",
        "Deployment to production completed with zero failed readiness probes across three availability zones.",
        "Memory utilization on node beta stands at sixty four percent with eleven gigabytes available.",
        "Searching nonstop flights to Delhi for next Tuesday morning with flexible cancellation.",
        "I verified the telemetry ledger checksum and notified the quality assurance channel.",
    ]

    # Warm once outside timed loop when neural weights are active
    if load_pipeline and tts.pipeline_loaded:
        async for _ in tts.synthesize_stream("Warmup check."):
            pass

    exact_matches = 0
    within_one_matches = 0
    flush_times: list[float] = []
    ttfa_samples_ms: list[float] = []
    audio_sec_total = 0.0
    synth_wall_sec_total = 0.0

    try:
        for trial in range(num_trials):
            sentence = utterances[trial % len(utterances)]
            ring = AudioRingBuffer(sample_rate_hz=24000, capacity_ms=8000, jitter_compensation_ms=45.0)
            store = DualHorizonStore(recovery_ttl_sec=6.0, commit_ratio=0.5)
            rollback = RollbackEngine(store=store, jitter_compensation_ms=45.0)

            turn_id = f"eval_{trial:03d}"
            epoch = ring.begin_turn(turn_id)
            store.begin_assistant_turn(turn_id)

            all_tokens = []
            first_chunk = True
            t_trial0 = time.perf_counter()
            async for chunk in tts.synthesize_stream(sentence):
                if first_chunk:
                    ttfa_samples_ms.append(round((time.perf_counter() - t_trial0) * 1000.0, 2))
                    first_chunk = False
                all_tokens.extend(chunk.word_alignments)
                store.append_speculative_tokens(chunk.word_alignments)
                ring.write_pcm(chunk.pcm_s16le, epoch=epoch)
                audio_sec_total += (len(chunk.pcm_s16le) / 2) / 24000.0
            synth_wall_sec_total += time.perf_counter() - t_trial0

            total_bytes = ring.available_bytes
            cut_fraction = float(rng.uniform(0.15, 0.85))
            bytes_to_play = int(total_bytes * cut_fraction)
            bytes_to_play -= bytes_to_play % ring.bytes_per_sample
            ring.read_pcm(bytes_to_play)

            receipt = ring.flush()
            flush_times.append(receipt.flush_duration_ms)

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
    finally:
        tts.close()

    rtf = audio_sec_total / max(synth_wall_sec_total, 1e-6)
    return RollbackEvalReport(
        backend=tts.backend_name,
        num_trials=num_trials,
        exact_matches=exact_matches,
        within_one_word_matches=within_one_matches,
        raa_exact_pct=round((exact_matches / num_trials) * 100.0, 2),
        raa_within_one_pct=round((within_one_matches / num_trials) * 100.0, 2),
        mean_flush_ms=round(float(np.mean(flush_times)), 4),
        realtime_multiple=round(rtf, 2),
        ttfa_p50_ms=round(float(np.percentile(ttfa_samples_ms, 50)), 2) if ttfa_samples_ms else 0.0,
        ttfa_p95_ms=round(float(np.percentile(ttfa_samples_ms, 95)), 2) if ttfa_samples_ms else 0.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-tts", action="store_true", help="Run evaluation with neural Kokoro weights")
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--accelerator", type=str, default="auto")
    args = parser.parse_args()

    num_trials = args.trials if args.trials is not None else (10 if args.live_tts else 60)
    report = asyncio.run(
        evaluate_rollback_accuracy(
            num_trials=num_trials,
            load_pipeline=args.live_tts,
            accelerator=args.accelerator,
        )
    )
    print(json.dumps(report.__dict__, indent=2))


if __name__ == "__main__":
    main()
