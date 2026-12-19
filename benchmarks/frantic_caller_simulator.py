"""Synthetic Frantic Caller simulator injecting noise, backchannels, pauses, and mid-turn pivots."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from services.agent_core.arbitrator.prosody_analyzer import ProsodyFeatures
from services.agent_core.arbitrator.vad_engine import VADFrameResult
from services.agent_core.arbitrator.visual_cues import VisualCueFeatures
from services.agent_core.main import CallingAgentSession
from services.agent_core.schemas import (
    AgentSpeechState,
    IntentStatus,
    PitchContour,
    TurnClassification,
)


@dataclass(frozen=True)
class FranticCallerReport:
    total_backchannel_noise_events: int
    true_backchannels_bypassed: int
    firr_pct: float
    barge_in_stop_latencies_ms: list[float]
    stop_p50_ms: float
    stop_p95_ms: float
    multi_context_trials: int
    multi_context_passed: int
    mcrs_pct: float
    recovery_passed: bool


def make_sine_pcm(freq_hz: float, duration_ms: int, amplitude: float, sample_rate_hz: int = 16000) -> bytes:
    t = np.arange(int((duration_ms / 1000.0) * sample_rate_hz), dtype=np.float32) / sample_rate_hz
    wave = np.sin(2.0 * np.pi * freq_hz * t) * amplitude
    return np.clip(wave * 32767.0, -32768.0, 32767.0).astype(np.int16).tobytes()


def make_noise_pcm(duration_ms: int, amplitude: float = 0.01, seed: int = 0, sample_rate_hz: int = 16000) -> bytes:
    rng = np.random.default_rng(seed)
    n = int((duration_ms / 1000.0) * sample_rate_hz)
    noise = rng.normal(0.0, amplitude, size=n).astype(np.float32)
    return np.clip(noise * 32767.0, -32768.0, 32767.0).astype(np.int16).tobytes()


async def run_frantic_caller_suite() -> FranticCallerReport:
    """Runs all synthetic full-duplex stress scenarios and measures FIRR, L_stop, and MCRS."""
    session = CallingAgentSession(session_id="bench_frantic_01")
    await session.start()

    try:
        # ------------------------------------------------------------------
        # 1. Backchannel & Ambient Noise Bypass Evaluation -> FIRR
        # ------------------------------------------------------------------
        backchannel_cases = [
            ("uh-huh", 240.0, 0.78, True),
            ("yeah", 200.0, 0.72, True),
            ("mm-hmm", 260.0, 0.80, True),
            ("okay", 210.0, 0.65, False),
            ("right", 190.0, 0.75, True),
            ("got it", 280.0, 0.60, False),
            ("sure", 220.0, 0.68, True),
            ("i see", 250.0, 0.64, True),
            ("yep", 170.0, 0.70, False),
            ("", 40.0, 0.0, False),  # short cough / click transient
            ("", 60.0, 0.0, False),  # brief ambient pop
            ("ok", 180.0, 0.82, True),
        ]

        bypassed = 0
        for text, dur_ms, nod_prob, nod_flag in backchannel_cases:
            vad_res = VADFrameResult(
                vad_prob=0.82 if text else 0.32,
                is_speech=bool(text),
                speech_duration_ms=dur_ms,
                silence_duration_ms=0.0,
                backend="bench_probe",
            )
            prosody_res = ProsodyFeatures(
                rms_energy=0.06,
                noise_floor_rms=0.03,
                rel_energy=1.6,
                pitch_hz=175.0,
                pitch_slope_hz_per_sec=2.0,
                falling_pitch_prob=0.0,
                energy_decay_ratio=0.1,
                contour=PitchContour.FLAT_AFFIRMATIVE,
            )
            vis_res = VisualCueFeatures(
                lip_aperture_ratio=0.22 if text else 0.04,
                lip_velocity=0.20 if text else 0.03,
                gaze_averted=False,
                gaze_aversion_prob=0.05,
                head_nod_detected=nod_flag,
                head_nod_prob=nod_prob,
                backend="bench_landmarks",
            )
            dec = session.fusion.evaluate(
                agent_state=AgentSpeechState.SPEAKING,
                vad=vad_res,
                prosody=prosody_res,
                visual=vis_res,
                transcript=text,
                timestamp_ms=int(time.time() * 1000),
            )
            # Bypassed if NOT classified as HARD_BARGE_IN
            if dec is None or dec.classification != TurnClassification.HARD_BARGE_IN:
                bypassed += 1

        firr_pct = (bypassed / len(backchannel_cases)) * 100.0

        # ------------------------------------------------------------------
        # 2. Hard Barge-In Stop Latency (L_stop P50 / P95)
        # ------------------------------------------------------------------
        stop_latencies: list[float] = []
        for idx in range(25):
            epoch = session.ring_buffer.begin_turn(f"bench_barge_{idx}")
            session.store.begin_assistant_turn(f"bench_barge_{idx}")
            async for chunk in session.tts.synthesize_stream(
                "Checking cluster nodes alpha and beta across regional availability zones right now."
            ):
                session.store.append_speculative_tokens(chunk.word_alignments)
                session.ring_buffer.write_pcm(chunk.pcm_s16le, epoch=epoch)

            session.ring_buffer.read_pcm(12000)  # ~250ms played
            t0 = time.perf_counter_ns()
            receipt, _ = await session.handle_hard_barge_in()
            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            assert session.ring_buffer.available_bytes == 0
            stop_latencies.append(round(elapsed_ms, 4))

        stop_p50 = float(np.percentile(stop_latencies, 50))
        stop_p95 = float(np.percentile(stop_latencies, 95))

        # ------------------------------------------------------------------
        # 3. Multi-Context Retention Score (MCRS) across Pause & Pivot Dialogues
        # ------------------------------------------------------------------
        pivot_dialogues = [
            (
                "Check server A",
                "wait, actually pull logs for server B first, and also check memory",
                "node_a",
                "node_b",
                "get_memory_stats",
            ),
            (
                "Deploy to staging",
                "actually push straight to prod, and also notify the QA channel",
                "staging",
                "production",
                "notify_channel",
            ),
            (
                "Book a flight to Mumbai",
                "actually book to Delhi, and also notify the ops channel",
                "Mumbai",
                "Delhi",
                "notify_channel",
            ),
            (
                "Check node alpha logs",
                "never mind, check node beta logs instead, plus check cpu",
                "node_alpha",
                "node_beta",
                "get_cpu_stats",
            ),
            (
                "Pull logs for server 1",
                "wait actually check server 2 first, and also give me the memory stats",
                "node_1",
                "node_2",
                "get_memory_stats",
            ),
        ]

        mcrs_passed = 0
        for d_idx, (pre_pause, post_pause, old_marker, new_marker, expected_pending_action) in enumerate(pivot_dialogues):
            sub_sess = CallingAgentSession(session_id=f"bench_mcrs_{d_idx}")
            await sub_sess.start()
            try:
                sub_sess._pre_pause_partial = pre_pause
                await sub_sess.reconciler.reconcile(sub_sess.dag, pre_pause, post_pause)
                snap = sub_sess.dag.snapshot()

                superseded_ok = any(
                    n.status == IntentStatus.SUPERSEDED
                    and (old_marker.lower() in n.utterance_span.lower() or old_marker in str(n.entities.values()))
                    for n in snap.nodes
                )
                active_ok = any(
                    n.status == IntentStatus.ACTIVE
                    and (new_marker.lower() in n.utterance_span.lower() or new_marker in str(n.entities.values()))
                    for n in snap.nodes
                )
                pending_ok = any(
                    n.status == IntentStatus.PENDING
                    and n.entities.get("action") == expected_pending_action
                    for n in snap.nodes
                )
                if superseded_ok and active_ok and pending_ok:
                    mcrs_passed += 1
            finally:
                await sub_sess.close()

        mcrs_pct = (mcrs_passed / len(pivot_dialogues)) * 100.0

        # ------------------------------------------------------------------
        # 4. False-Alarm Prosodic Recovery within 6s TTL
        # ------------------------------------------------------------------
        rec_sess = CallingAgentSession(session_id="bench_recovery")
        await rec_sess.start()
        try:
            epoch = rec_sess.ring_buffer.begin_turn("turn_rec")
            rec_sess.store.begin_assistant_turn("turn_rec")
            async for chunk in rec_sess.tts.synthesize_stream(
                "I checked server alpha and its CPU load remains completely nominal."
            ):
                rec_sess.store.append_speculative_tokens(chunk.word_alignments)
                rec_sess.ring_buffer.write_pcm(chunk.pcm_s16le, epoch=epoch)
            rec_sess.ring_buffer.read_pcm(24000)  # 500ms played
            _, dh_after_barge = await rec_sess.handle_hard_barge_in()
            rec_state = await rec_sess.process_user_utterance("oh sorry, go ahead")
            recovery_ok = (
                len(dh_after_barge.rolled_back_words) > 0
                and rec_state.generation_state.value == "RECOVERED"
                and any(w in rec_state.committed_transcript_after_rollback for w in dh_after_barge.rolled_back_words)
            )
        finally:
            await rec_sess.close()

        return FranticCallerReport(
            total_backchannel_noise_events=len(backchannel_cases),
            true_backchannels_bypassed=bypassed,
            firr_pct=round(firr_pct, 2),
            barge_in_stop_latencies_ms=stop_latencies,
            stop_p50_ms=round(stop_p50, 4),
            stop_p95_ms=round(stop_p95, 4),
            multi_context_trials=len(pivot_dialogues),
            multi_context_passed=mcrs_passed,
            mcrs_pct=round(mcrs_pct, 2),
            recovery_passed=recovery_ok,
        )
    finally:
        await session.close()
