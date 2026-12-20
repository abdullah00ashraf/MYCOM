"""Evaluates Memory Rollback Alignment Accuracy (RAA), RTF, TTFA, and multi-clause underruns."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import dataclass

import numpy as np

from services.agent_core.memory.dual_horizon_store import DualHorizonStore
from services.agent_core.memory.rollback_engine import RollbackEngine
from services.agent_core.synthesis.kokoro_engine import KokoroEngine, split_streaming_clauses
from services.agent_core.transport.audio_ring_buffer import AudioRingBuffer


@dataclass(frozen=True)
class RollbackEvalReport:
    backend: str
    ov_device: str
    num_trials: int
    exact_matches: int
    within_one_word_matches: int
    raa_exact_pct: float
    raa_within_one_pct: float
    mean_flush_ms: float
    realtime_multiple: float
    ttfa_p50_ms: float
    ttfa_p95_ms: float
    underrun_events: int
    non_silent_verified: bool


async def measure_multiclause_underruns(
    tts: KokoroEngine,
    text: str = (
        "Checking node alpha now. Memory pressure across all containers stays balanced and healthy, "
        "while background telemetry checkpoints continue flushing reliably without any dropped packets."
    ),
) -> int:
    """Streams 3+ consecutive clauses via async producer-consumer and counts ring-buffer underruns."""
    clauses = split_streaming_clauses(
        text,
        first_clause_max_words=tts.first_clause_max_words,
        clause_max_words=tts.clause_max_words,
    )
    assert len(clauses) >= 3, f"Expected >=3 clauses, got {len(clauses)}: {clauses}"

    ring = AudioRingBuffer(sample_rate_hz=tts.sample_rate_hz, capacity_ms=8000, jitter_compensation_ms=45.0)
    epoch = ring.begin_turn("underrun_probe")
    queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=3)

    async def _producer() -> None:
        try:
            async for chunk in tts.synthesize_stream(text):
                await queue.put(chunk.pcm_s16le)
        finally:
            await queue.put(None)

    prod_task = asyncio.create_task(_producer())
    stream_eof = False
    frame_ms = 20
    pace_start: float | None = None
    pace_step = 0

    try:
        while True:
            while not queue.empty():
                item = queue.get_nowait()
                if item is None:
                    stream_eof = True
                else:
                    ring.write_pcm(item, epoch=epoch)

            if ring.available_bytes > 0:
                _ = ring.read_frame(frame_ms, expect_more=not stream_eof)
                if pace_start is None:
                    pace_start = time.perf_counter()
                pace_step += 1
                target_t = pace_start + (pace_step * 0.020)
                rem = target_t - time.perf_counter()
                if rem > 0:
                    await asyncio.sleep(rem)
            elif stream_eof:
                break
            else:
                item = await queue.get()
                if item is None:
                    stream_eof = True
                else:
                    ring.write_pcm(item, epoch=epoch)
    finally:
        if not prod_task.done():
            prod_task.cancel()
        await asyncio.gather(prod_task, return_exceptions=True)

    return ring.underrun_events


async def evaluate_rollback_accuracy(
    num_trials: int = 60,
    seed: int = 42,
    load_pipeline: bool = False,
    accelerator: str = "auto",
    ov_device: str = "auto",
) -> RollbackEvalReport:
    """Runs randomized acoustic barge-ins and measures RAA, RTF, non-silent Clause-1 TTFA, and underruns."""
    rng = np.random.default_rng(seed)
    tts = KokoroEngine(
        sample_rate_hz=24000,
        load_pipeline=load_pipeline,
        accelerator=accelerator,
        ov_device=ov_device,
    )

    utterances = [
        "I checked server alpha and its CPU load is nominal across all eight cores right now.",
        "Deployment to production completed with zero failed readiness probes across three availability zones.",
        "Memory utilization on node beta stands at sixty four percent with eleven gigabytes available.",
        "Searching nonstop flights to Delhi for next Tuesday morning with flexible cancellation.",
        "I verified the telemetry ledger checksum and notified the quality assurance channel.",
    ]

    if load_pipeline and tts.pipeline_loaded:
        async for _ in tts.synthesize_stream("Warmup check."):
            pass

    exact_matches = 0
    within_one_matches = 0
    flush_times: list[float] = []
    ttfa_samples_ms: list[float] = []
    audio_sec_total = 0.0
    synth_wall_sec_total = 0.0
    non_silent_all = True
    underrun_events = 0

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
            first_nonsilent_recorded = False
            t_trial0 = time.perf_counter()
            async for chunk in tts.synthesize_stream(sentence):
                samples = np.frombuffer(chunk.pcm_s16le, dtype=np.int16)
                has_signal = samples.size > 0 and int(np.max(np.abs(samples))) > 0
                non_silent_all = non_silent_all and has_signal
                if not first_nonsilent_recorded and has_signal:
                    ttfa_samples_ms.append(round((time.perf_counter() - t_trial0) * 1000.0, 2))
                    first_nonsilent_recorded = True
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

        underrun_events = await measure_multiclause_underruns(tts)
    finally:
        tts.close()

    rtf = audio_sec_total / max(synth_wall_sec_total, 1e-6)
    return RollbackEvalReport(
        backend=tts.backend_name,
        ov_device=tts.ov_device_active,
        num_trials=num_trials,
        exact_matches=exact_matches,
        within_one_word_matches=within_one_matches,
        raa_exact_pct=round((exact_matches / num_trials) * 100.0, 2),
        raa_within_one_pct=round((within_one_matches / num_trials) * 100.0, 2),
        mean_flush_ms=round(float(np.mean(flush_times)), 4),
        realtime_multiple=round(rtf, 2),
        ttfa_p50_ms=round(float(np.percentile(ttfa_samples_ms, 50)), 2) if ttfa_samples_ms else 0.0,
        ttfa_p95_ms=round(float(np.percentile(ttfa_samples_ms, 95)), 2) if ttfa_samples_ms else 0.0,
        underrun_events=underrun_events,
        non_silent_verified=non_silent_all,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-tts", action="store_true", help="Run evaluation with neural Kokoro weights")
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--accelerator", type=str, default="auto")
    parser.add_argument("--ov-device", type=str, default="auto")
    args = parser.parse_args()

    num_trials = args.trials if args.trials is not None else (10 if args.live_tts else 60)
    report = asyncio.run(
        evaluate_rollback_accuracy(
            num_trials=num_trials,
            load_pipeline=args.live_tts,
            accelerator=args.accelerator,
            ov_device=args.ov_device,
        )
    )
    print(json.dumps(report.__dict__, indent=2))


if __name__ == "__main__":
    main()
