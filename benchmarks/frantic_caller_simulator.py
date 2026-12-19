"""Real-PCM Frantic Caller simulator injecting acoustic speech, noise, pauses, and mid-turn pivots."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from services.agent_core.arbitrator.visual_cues import VisualCuesExtractor
from services.agent_core.main import CallingAgentSession
from services.agent_core.schemas import (
    AgentSpeechState,
    IntentStatus,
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


def synth_formant_frames(
    duration_ms: int,
    f0_hz: float = 168.0,
    amplitude: float = 0.14,
    sample_rate_hz: int = 16000,
) -> list[bytes]:
    """Generates contiguous 20ms 16kHz PCM frames with multi-harmonic speech formants."""
    n_samples = int((duration_ms / 1000.0) * sample_rate_hz)
    t = np.arange(n_samples, dtype=np.float32) / sample_rate_hz
    f0_traj = f0_hz + 14.0 * np.sin(2.0 * np.pi * 3.0 * t)
    phase = 2.0 * np.pi * np.cumsum(f0_traj) / sample_rate_hz
    syllable_env = 0.65 + 0.35 * np.sin(2.0 * np.pi * 4.5 * t)
    wave = (
        0.50 * np.sin(phase)
        + 0.30 * np.sin(2.0 * phase)
        + 0.20 * np.sin(3.0 * phase)
    ) * amplitude * syllable_env
    pcm = np.clip(wave * 32767.0, -32768.0, 32767.0).astype(np.int16)
    step = int(0.02 * sample_rate_hz)
    return [pcm[i : i + step].tobytes() for i in range(0, len(pcm), step) if len(pcm[i : i + step]) == step]


def synth_cough_frames(duration_ms: int, amplitude: float = 0.25, seed: int = 9, sample_rate_hz: int = 16000) -> list[bytes]:
    rng = np.random.default_rng(seed)
    n_samples = int((duration_ms / 1000.0) * sample_rate_hz)
    noise = rng.normal(0.0, amplitude, size=n_samples).astype(np.float32)
    pcm = np.clip(noise * 32767.0, -32768.0, 32767.0).astype(np.int16)
    step = int(0.02 * sample_rate_hz)
    return [pcm[i : i + step].tobytes() for i in range(0, len(pcm), step) if len(pcm[i : i + step]) == step]


def _make_nod_landmarks(nose_y: float, aperture: float = 0.05) -> np.ndarray:
    pts = np.zeros((478, 2), dtype=np.float32)
    pts[VisualCuesExtractor.LEFT_MOUTH_CORNER] = [0.40, 0.70]
    pts[VisualCuesExtractor.RIGHT_MOUTH_CORNER] = [0.60, 0.70]
    pts[VisualCuesExtractor.UPPER_INNER_LIP] = [0.50, 0.70 - aperture * 0.5]
    pts[VisualCuesExtractor.LOWER_INNER_LIP] = [0.50, 0.70 + aperture * 0.5]
    pts[VisualCuesExtractor.LEFT_EYE_OUTER] = [0.35, 0.40]
    pts[VisualCuesExtractor.LEFT_EYE_INNER] = [0.45, 0.40]
    pts[VisualCuesExtractor.RIGHT_EYE_INNER] = [0.55, 0.40]
    pts[VisualCuesExtractor.RIGHT_EYE_OUTER] = [0.65, 0.40]
    pts[VisualCuesExtractor.LEFT_IRIS_CENTER] = [0.40, 0.40]
    pts[VisualCuesExtractor.RIGHT_IRIS_CENTER] = [0.60, 0.40]
    pts[VisualCuesExtractor.NOSE_TIP] = [0.50, nose_y]
    return pts


async def run_frantic_caller_suite() -> FranticCallerReport:
    """Runs end-to-end real-PCM full-duplex scenarios through Layer 1-5 (no mocked Layer 2 structs)."""
    session = CallingAgentSession(session_id="bench_frantic_01")
    await session.start()

    try:
        # ------------------------------------------------------------------
        # 1. End-to-End Real-PCM Backchannel & Cough Bypass Evaluation -> FIRR
        # ------------------------------------------------------------------
        backchannel_cases = [
            ("uh-huh", 220, True),
            ("yeah", 200, True),
            ("mm-hmm", 240, True),
            ("okay", 200, False),
            ("right", 180, True),
            ("got it", 240, False),
            ("sure", 220, True),
            ("i see", 240, True),
            ("yep", 180, False),
            ("", 220, False),  # 220ms broadband cough transient
            ("", 120, False),  # 120ms ambient burst
            ("ok", 180, True),
        ]

        bypassed = 0
        for idx, (text, dur_ms, has_nod) in enumerate(backchannel_cases):
            session.vad.reset()
            session.prosody.reset()
            session.visual_cues.reset()
            session.asr.reset()
            session._partial_transcript_buf = ""
            session.agent_state = AgentSpeechState.SPEAKING

            # Feed real MediaPipe landmark sequence if user is nodding
            if has_nod:
                for step_i, ny in enumerate([0.50, 0.54, 0.50, 0.46, 0.50]):
                    session._latest_visual = session.visual_cues.extract_from_landmarks(
                        _make_nod_landmarks(ny, aperture=0.06),
                        timestamp_ms=step_i * 250,
                    )
            else:
                session._latest_visual = session.visual_cues.extract_from_landmarks(
                    _make_nod_landmarks(0.50, aperture=0.02),
                    timestamp_ms=0,
                )

            frames = (
                synth_formant_frames(dur_ms, amplitude=0.11)
                if text
                else synth_cough_frames(dur_ms, amplitude=0.28, seed=idx + 1)
            )
            interrupted = False
            for f_idx, frame in enumerate(frames):
                hint = text if (text and f_idx == len(frames) - 1) else None
                dec = await session.ingest_audio_frame(frame, transcript_hint=hint)
                if dec is not None and dec.classification == TurnClassification.HARD_BARGE_IN:
                    interrupted = True
            if not interrupted:
                bypassed += 1

        firr_pct = (bypassed / len(backchannel_cases)) * 100.0

        # ------------------------------------------------------------------
        # 2. Hard Barge-In Stop Latency (L_stop P50 / P95) via ingest_audio_frame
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

            session.ring_buffer.read_pcm(12000)
            session.agent_state = AgentSpeechState.SPEAKING
            session.vad.reset()
            session.prosody.reset()
            session.asr.reset()
            session._partial_transcript_buf = ""

            loud_frames = synth_formant_frames(520, amplitude=0.35)
            # Pre-feed speech frames, then time the final onset crossing HARD_BARGE_IN
            for lf in loud_frames[:-1]:
                await session.ingest_audio_frame(lf)
            t0 = time.perf_counter_ns()
            dec = await session.ingest_audio_frame(loud_frames[-1], transcript_hint="wait stop")
            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            assert dec is not None and dec.classification == TurnClassification.HARD_BARGE_IN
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
                "Explain the auth bug on service X",
                "wait, skip service X, check service Y instead, and don't forget to summarize the memory spike",
                "service X",
                "service Y",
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
            rec_sess.ring_buffer.read_pcm(24000)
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
