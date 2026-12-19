"""Main LiveKit Agent Worker, Three-Plane Session Orchestrator, and FastAPI/WS Gateway."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import json
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import structlog
from fastapi import FastAPI, HTTPException, Query, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, Gauge, Histogram, generate_latest

from services.agent_core.arbitrator.decision_fusion import DecisionFusion
from services.agent_core.arbitrator.eou_classifier import EOUClassifier
from services.agent_core.arbitrator.prosody_analyzer import ProsodyAnalyzer
from services.agent_core.arbitrator.vad_engine import VADEngine
from services.agent_core.arbitrator.visual_cues import VisualCueFeatures, VisualCuesExtractor
from services.agent_core.config import AgentConfig, load_agent_config
from services.agent_core.event_bus import EventBus, Plane
from services.agent_core.memory.dual_horizon_store import DualHorizonStore
from services.agent_core.memory.intent_dag import IntentDAGManager
from services.agent_core.memory.intent_reconciler import IntentReconciler
from services.agent_core.memory.redis_checkpoint import RedisCheckpointStore
from services.agent_core.memory.rollback_engine import RollbackEngine
from services.agent_core.perception.omni_encoder import OmniFrameEncoder
from services.agent_core.perception.whisper_streaming import WhisperStreamingASR
from services.agent_core.reasoning.llm_client import StreamingLLMClient
from services.agent_core.reasoning.prompt_assembler import PromptAssembler
from services.agent_core.reasoning.speculative_manager import SpeculativeManager
from services.agent_core.reasoning.tool_executor import ToolExecutor
from services.agent_core.schemas import (
    ActionDirective,
    AgentSpeechState,
    DualHorizonState,
    GenerationState,
    LatencyTelemetry,
    TurnArbitrationDecision,
    TurnClassification,
)
from services.agent_core.security import (
    is_development_env,
    issue_session_token,
    parse_allowed_origins,
    validate_runtime_secrets,
    verify_session_token,
)
from services.agent_core.synthesis.alignment_tracker import AlignmentTracker
from services.agent_core.synthesis.kokoro_engine import KokoroEngine
from services.agent_core.synthesis.prosodic_recovery import ProsodicRecoveryEngine
from services.agent_core.transport.audio_ring_buffer import AudioRingBuffer, FlushReceipt
from services.agent_core.transport.datachannel_sync import DataChannelSync
from services.agent_core.transport.video_sampler import VideoSampler
from services.agent_core.transport.webrtc_session import WebRTCSession

logger = structlog.get_logger(__name__)


class CallingAgentSession:
    """Self-contained full-duplex calling session unifying Layers 1 through 5."""

    def __init__(
        self,
        session_id: str,
        config: AgentConfig | None = None,
        use_remote_llm: bool | None = None,
        use_remote_redis: bool | None = None,
        checkpoint_store: RedisCheckpointStore | None = None,
    ) -> None:
        self.session_id = session_id
        self.config = config or load_agent_config()

        resolved_remote_llm = self.config.reasoning.use_remote_llm if use_remote_llm is None else use_remote_llm
        resolved_remote_redis = (
            self.config.memory.enable_remote_redis if use_remote_redis is None else use_remote_redis
        )

        self.bus = EventBus()
        self.ring_buffer = AudioRingBuffer(
            sample_rate_hz=self.config.runtime.outbound_sample_rate_hz,
            channels=self.config.runtime.channels,
            capacity_ms=self.config.transport.ring_buffer_capacity_ms,
            jitter_compensation_ms=self.config.transport.jitter_buffer_compensation_ms,
        )
        self.webrtc = WebRTCSession(
            session_id=session_id,
            event_bus=self.bus,
            ring_buffer=self.ring_buffer,
            settings=self.config.transport,
        )
        self.video_sampler = VideoSampler(
            idle_fps=self.config.runtime.video_idle_fps,
            active_fps=self.config.runtime.video_burst_fps,
        )
        self.datachannel = DataChannelSync(self.bus)

        # Layer 2 Arbitrator
        self.vad = VADEngine(
            model_path=self.config.arbitrator.vad_model_path,
            sample_rate_hz=self.config.runtime.sample_rate_hz,
            frame_duration_ms=self.config.runtime.frame_duration_ms,
            speech_threshold=self.config.arbitrator.speech_threshold,
            stop_threshold=self.config.arbitrator.stop_threshold,
        )
        self.prosody = ProsodyAnalyzer(
            sample_rate_hz=self.config.runtime.sample_rate_hz,
            frame_duration_ms=self.config.runtime.frame_duration_ms,
        )
        self.visual_cues = VisualCuesExtractor(fps=float(self.config.runtime.video_sample_fps))
        self.eou = EOUClassifier()
        self.fusion = DecisionFusion(settings=self.config.arbitrator, eou_classifier=self.eou)

        # Layer 3A Perception
        self.asr = WhisperStreamingASR(
            sample_rate_hz=self.config.runtime.sample_rate_hz,
            load_model=self.config.runtime.enable_live_asr_load,
        )
        self.omni_encoder = OmniFrameEncoder(sample_rate_hz=self.config.runtime.sample_rate_hz)

        # Layer 4 Memory & Intent DAG
        self.store = DualHorizonStore(
            recovery_ttl_sec=self.config.memory.recovery_cache_ttl_sec,
            commit_ratio=self.config.memory.word_commit_threshold_ratio,
            max_committed_turns=self.config.memory.max_committed_turns,
        )
        self.rollback = RollbackEngine(
            store=self.store,
            event_bus=self.bus,
            jitter_compensation_ms=self.config.transport.jitter_buffer_compensation_ms,
        )
        self.dag = IntentDAGManager(session_id=session_id)
        self.reconciler = IntentReconciler(
            reconciler_url=self.config.reasoning.reconciler_url,
            reconciler_model=self.config.reasoning.reconciler_model,
            use_remote_llm=resolved_remote_llm,
        )
        self.checkpoint = checkpoint_store or RedisCheckpointStore(
            redis_url=self.config.memory.redis_url,
            ttl_sec=self.config.memory.checkpoint_ttl_sec,
            enable_remote=resolved_remote_redis,
        )

        # Layer 3B Reasoning
        self.llm = StreamingLLMClient(
            base_url=self.config.reasoning.primary_url,
            model=self.config.reasoning.primary_model,
            timeout_sec=self.config.reasoning.llm_timeout_sec,
            max_tokens=self.config.reasoning.max_tokens,
            temperature=self.config.reasoning.temperature,
            use_remote=resolved_remote_llm,
        )
        self.prompt_assembler = PromptAssembler()
        self.speculative = SpeculativeManager(
            llm_client=self.llm,
            prompt_assembler=self.prompt_assembler,
            enabled=self.config.reasoning.speculative_prefetch_enabled,
        )
        self.tools = ToolExecutor()

        # Layer 5 Synthesis
        self.tts = KokoroEngine(
            sample_rate_hz=self.config.runtime.outbound_sample_rate_hz,
            load_pipeline=self.config.runtime.enable_live_tts_load,
        )
        self.alignment = AlignmentTracker(
            store=self.store,
            event_bus=self.bus,
            commit_ratio=self.config.memory.word_commit_threshold_ratio,
        )
        self.recovery = ProsodicRecoveryEngine()

        self._turn_lock = asyncio.Lock()
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._pending_confirmations: dict[str, dict[str, Any]] = {}
        self.agent_state: AgentSpeechState = AgentSpeechState.LISTENING
        self._turn_seq = 0
        self._active_turn_id: str | None = None
        self._active_epoch: int = 0
        self._active_cancel_event = asyncio.Event()
        self._active_generation_task: asyncio.Task[None] | None = None
        self._partial_transcript_buf: str = ""
        self._pre_pause_partial: str = ""
        self._latest_visual: VisualCueFeatures | None = None
        self._last_decision: TurnArbitrationDecision | None = None
        self._last_latency = LatencyTelemetry(timestamp_ms=int(time.time() * 1000))

    async def start(self) -> None:
        self.datachannel.attach()
        await self.bus.start()
        await self.checkpoint.connect()
        await self.rehydrate_from_checkpoint()
        await self.webrtc.connect()

    async def rehydrate_from_checkpoint(self) -> bool:
        """Restores prior EpisodicIntentDAG across WS/ICE reconnects."""
        persisted = await self.checkpoint.load_dag(self.session_id)
        if persisted is not None and persisted.nodes:
            self.dag.restore_snapshot(persisted)
            return True
        return False

    async def close(self) -> None:
        for task in list(self._background_tasks):
            if not task.done():
                task.cancel()
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
        self._background_tasks.clear()
        await self.cancel_active_response()
        await self.speculative.cancel_prefetch()
        await self.tools.cancel_all()
        await self.webrtc.disconnect()
        await self.checkpoint.close()
        self.tts.close()
        self.visual_cues.close()
        self.datachannel.detach()
        await self.bus.stop()

    def submit_user_utterance(
        self,
        utterance: str,
        timestamp_ms: int | None = None,
        is_post_pause_continuation: bool = False,
        stream_delay_ms: float = 20.0,
    ) -> asyncio.Task[DualHorizonState]:
        """Schedules user utterance handling on a supervised background task so WS never blocks."""
        task = asyncio.create_task(
            self.process_user_utterance(
                utterance=utterance,
                timestamp_ms=timestamp_ms,
                is_post_pause_continuation=is_post_pause_continuation,
                stream_delay_ms=stream_delay_ms,
                background_tts=True,
            ),
            name=f"user-turn-{self._turn_seq + 1}",
        )
        self._background_tasks.add(task)

        def _on_done(done_task: asyncio.Task[DualHorizonState]) -> None:
            self._background_tasks.discard(done_task)
            if not done_task.cancelled():
                exc = done_task.exception()
                if exc is not None:
                    logger.exception("background_user_turn_failed", error=str(exc))

        task.add_done_callback(_on_done)
        return task

    async def cancel_active_response(self) -> None:
        self._active_cancel_event.set()
        if self._active_generation_task is not None and not self._active_generation_task.done():
            self._active_generation_task.cancel()
            try:
                await self._active_generation_task
            except asyncio.CancelledError:
                pass
            self._active_generation_task = None

    async def handle_hard_barge_in(
        self,
        played_ms_override: float | None = None,
        now_monotonic: float | None = None,
    ) -> tuple[FlushReceipt, DualHorizonState]:
        """Executes Control Plane HARD_BARGE_IN preemption (< 15ms ring buffer drop + rollback)."""
        self._active_cancel_event.set()
        receipt = await self.webrtc.flush_outbound_on_barge_in()
        await self.cancel_active_response()
        await self.speculative.cancel_prefetch()
        await self.tools.cancel_all()

        if played_ms_override is not None:
            played_ms = played_ms_override
            apply_jitter = False
        elif self.alignment.has_client_ack and self.alignment.latest_client_ack_ms is not None:
            played_ms = self.alignment.latest_client_ack_ms
            apply_jitter = False
        else:
            played_ms = receipt.played_audio_ms
            apply_jitter = True

        self._partial_transcript_buf = ""
        self.asr.reset()
        dh_state = await self.rollback.rollback_on_interrupt(
            played_audio_ms=played_ms,
            apply_jitter_compensation=apply_jitter,
            now_monotonic=now_monotonic,
        )
        self.agent_state = AgentSpeechState.LISTENING
        self._last_latency = self._last_latency.model_copy(
            update={
                "barge_in_flush_ms": round(receipt.flush_duration_ms, 3),
                "timestamp_ms": int(time.time() * 1000),
            }
        )
        await self.bus.publish(Plane.FEEDBACK, "telemetry.latency", self._last_latency)
        return receipt, dh_state

    async def ingest_audio_frame(
        self,
        pcm_s16le: bytes,
        transcript_hint: str | None = None,
        timestamp_ms: int | None = None,
    ) -> TurnArbitrationDecision | None:
        """Processes one 20ms inbound 16kHz PCM frame through Layer 2 and 3A."""
        t0 = time.perf_counter_ns()
        ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
        vad_res = self.vad.process_pcm(pcm_s16le)
        prosody_res = self.prosody.analyze_pcm(pcm_s16le)
        media_ingest_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

        self.omni_encoder.append_audio(pcm_s16le)
        asr_t0 = time.perf_counter_ns()
        if transcript_hint is not None:
            asr_update = self.asr.feed_external_hypothesis(transcript_hint)
            self._partial_transcript_buf = asr_update.full_text
        else:
            asr_update = await self.asr.transcribe_chunk(pcm_s16le)
            if asr_update.full_text:
                self._partial_transcript_buf = asr_update.full_text
        asr_ms = (time.perf_counter_ns() - asr_t0) / 1_000_000.0

        arb_t0 = time.perf_counter_ns()
        decision = self.fusion.evaluate(
            agent_state=self.agent_state,
            vad=vad_res,
            prosody=prosody_res,
            visual=self._latest_visual,
            transcript=self._partial_transcript_buf,
            timestamp_ms=ts,
        )
        arb_ms = (time.perf_counter_ns() - arb_t0) / 1_000_000.0

        if decision is not None:
            self._last_decision = decision
            await self.bus.publish(Plane.CONTROL, "telemetry.arbitration", decision)
            await self._dispatch_decision(decision, media_ingest_ms, arb_ms, asr_ms)

        return decision

    async def ingest_video_frame(
        self,
        rgb_array: np.ndarray,
        timestamp_ms: int | None = None,
        speech_active: bool = False,
    ) -> VisualCueFeatures | None:
        ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
        sampled = self.video_sampler.process_frame(
            session_id=self.session_id,
            rgb_array=rgb_array,
            timestamp_ms=ts,
            speech_active=speech_active,
        )
        if sampled is None:
            return None
        self.omni_encoder.append_video_frame(sampled)
        cues = await asyncio.to_thread(self.visual_cues.process_rgb_frame, rgb_array, ts)
        self._latest_visual = cues
        return cues

    async def process_user_utterance(
        self,
        utterance: str,
        timestamp_ms: int | None = None,
        is_post_pause_continuation: bool = False,
        stream_delay_ms: float = 0.0,
        background_tts: bool = False,
    ) -> DualHorizonState:
        """Executes end-to-end Intent DAG reconciliation, reasoning, and aligned TTS synthesis."""
        async with self._turn_lock:
            # Atomic D-02 guard: if an assistant turn is still active, roll it back cleanly first
            if self.agent_state == AgentSpeechState.SPEAKING or (
                self._active_generation_task is not None and not self._active_generation_task.done()
            ):
                await self.handle_hard_barge_in()

            ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
            turn_t0 = time.perf_counter_ns()

            # Check 6-second prosodic recovery cache first ("sorry, go ahead")
            recovered_text = self.recovery.attempt_recovery(self.store, utterance)
            if recovered_text is not None:
                coro = self._synthesize_and_stream(
                    reply_text=recovered_text,
                    turn_t0_ns=turn_t0,
                    dag_ms=0.0,
                    ttft_ms=0.2,
                    cache_hit=True,
                    is_recovery=True,
                    stream_delay_ms=stream_delay_ms,
                )
                if background_tts:
                    await self.cancel_active_response()
                    self.agent_state = AgentSpeechState.SPEAKING
                    self._active_generation_task = asyncio.create_task(coro)
                    return self.store.snapshot()
                return await coro

            # Reconcile Intent DAG (MERGE | SUPERSEDE | APPEND_QUEUE | NEW_INTENT)
            reconcile_results = await self.reconciler.reconcile(
                dag=self.dag,
                previous_partial=self._pre_pause_partial if is_post_pause_continuation else "",
                new_utterance=utterance,
                timestamp_ms=ts,
            )
            self._pre_pause_partial = ""
            self._partial_transcript_buf = ""
            self.asr.reset()

            dag_ms = sum(r.latency_ms for r in reconcile_results)
            for res in reconcile_results:
                for cancelled_id in res.cancelled_intent_ids:
                    await self.tools.cancel_intent_tool(cancelled_id)

            # Trigger active intent diagnostic tool if applicable (gate privileged side-effect tools)
            for active_node in self.dag.active_intents():
                action = active_node.entities.get("action")
                if action in {"deploy"}:
                    conf_token = secrets.token_urlsafe(16)
                    self._pending_confirmations[active_node.intent_id] = {
                        "tool_name": action,
                        "entities": dict(active_node.entities),
                        "confirmation_token": conf_token,
                    }
                    await self.bus.publish_immediate(
                        Plane.CONTROL,
                        "control.confirmation_required",
                        {
                            "event_type": "CONFIRMATION_REQUIRED",
                            "intent_id": active_node.intent_id,
                            "tool_name": action,
                            "entities": active_node.entities,
                            "confirmation_token": conf_token,
                            "message": f"Approval required to execute '{action}' ({active_node.entities}).",
                        },
                    )
                elif action in {"check_logs", "get_memory_stats", "notify_channel"}:
                    rec = await self.tools.launch_for_intent(
                        active_node.intent_id,
                        action,
                        active_node.entities,
                    )
                    if rec.task is not None:
                        await rec.task

            if self.config.runtime.execution_mode == "omni":
                _ = self.omni_encoder.build_packet(self.session_id, transcript_hint=utterance)

            dag_snapshot = self.dag.snapshot()
            await self.bus.publish(Plane.DATA, "telemetry.intent_dag", dag_snapshot)
            await self.checkpoint.save_dag(dag_snapshot)

            self._turn_seq += 1
            user_turn_id = f"user_{self._turn_seq:04d}"
            self.store.add_user_turn(user_turn_id, utterance, timestamp_ms=ts)

            cache_hit, tokens, ttft_ms = await self.speculative.consume_or_stream(
                store=self.store,
                dag=self.dag,
                utterance=utterance,
                tool_outputs=self.tools.all_results(),
            )
            reply_text = "".join(tokens).strip()
            coro = self._synthesize_and_stream(
                reply_text=reply_text,
                turn_t0_ns=turn_t0,
                dag_ms=dag_ms,
                ttft_ms=ttft_ms,
                cache_hit=cache_hit,
                is_recovery=False,
                stream_delay_ms=stream_delay_ms,
            )
            if background_tts:
                await self.cancel_active_response()
                self.agent_state = AgentSpeechState.SPEAKING
                self._active_generation_task = asyncio.create_task(coro)
                return self.store.snapshot()
            return await coro

    async def confirm_tool_execution(
        self,
        intent_id: str,
        approved: bool,
        confirmation_token: str | None = None,
    ) -> Any:
        """Executes or discards a privileged tool only upon explicit out-of-band token approval."""
        pending = self._pending_confirmations.get(intent_id)
        if pending is None:
            return None
        if not approved:
            self._pending_confirmations.pop(intent_id, None)
            return "cancelled_by_user"
        expected = str(pending.get("confirmation_token", ""))
        if not confirmation_token or not hmac.compare_digest(expected, confirmation_token):
            logger.warning("confirm_tool_invalid_token", intent_id=intent_id)
            raise ValueError("Invalid or missing out-of-band confirmation_token")
        self._pending_confirmations.pop(intent_id, None)
        rec = await self.tools.launch_for_intent(
            intent_id,
            pending["tool_name"],
            pending["entities"],
        )
        if rec.task is not None:
            return await rec.task
        return rec.result

    async def _dispatch_decision(
        self,
        decision: TurnArbitrationDecision,
        media_ingest_ms: float,
        arb_ms: float,
        asr_ms: float,
    ) -> None:
        if decision.action_directive == ActionDirective.CONTINUE_AGENT_PLAYBACK:
            self._partial_transcript_buf = ""
            self.asr.reset()
            return

        if decision.action_directive == ActionDirective.RECONCILE_SOFT_CORRECTION:
            correction = self._partial_transcript_buf.strip()
            if correction:
                await self.reconciler.reconcile(
                    dag=self.dag,
                    previous_partial=self._pre_pause_partial,
                    new_utterance=correction,
                    timestamp_ms=decision.timestamp_ms,
                )
                await self.bus.publish(Plane.DATA, "telemetry.intent_dag", self.dag.snapshot())
                self._partial_transcript_buf = ""
                self.asr.reset()
            return

        if decision.action_directive == ActionDirective.FLUSH_AUDIO_AND_ROLLBACK:
            await self.handle_hard_barge_in()
            return

        if decision.action_directive == ActionDirective.TRIGGER_SPECULATIVE_PREFETCH:
            self._pre_pause_partial = self._partial_transcript_buf
            if self._pre_pause_partial:
                await self.reconciler.reconcile(
                    dag=self.dag,
                    previous_partial="",
                    new_utterance=self._pre_pause_partial,
                    timestamp_ms=decision.timestamp_ms,
                )
                await self.bus.publish(Plane.DATA, "telemetry.intent_dag", self.dag.snapshot())
                await self.speculative.start_prefetch(
                    store=self.store,
                    dag=self.dag,
                    utterance=self._pre_pause_partial,
                    tool_outputs=self.tools.all_results(),
                )
            return

        if decision.action_directive == ActionDirective.PROMOTE_SPECULATIVE_STREAM:
            utterance = self._partial_transcript_buf.strip()
            if utterance:
                is_cont = bool(self._pre_pause_partial)
                self._last_latency = self._last_latency.model_copy(
                    update={
                        "media_ingest_ms": round(media_ingest_ms, 3),
                        "arbitration_ms": round(arb_ms, 3),
                        "streaming_asr_ms": round(asr_ms, 3),
                    }
                )
                await self.process_user_utterance(
                    utterance=utterance,
                    timestamp_ms=decision.timestamp_ms,
                    is_post_pause_continuation=is_cont,
                )

    async def _synthesize_and_stream(
        self,
        reply_text: str,
        turn_t0_ns: int,
        dag_ms: float,
        ttft_ms: float,
        cache_hit: bool,
        is_recovery: bool,
        stream_delay_ms: float = 0.0,
    ) -> DualHorizonState:
        self._turn_seq += 1
        turn_id = f"turn_{self._turn_seq:04d}"
        self._active_turn_id = turn_id
        self._active_epoch = self.ring_buffer.begin_turn(turn_id)
        self.alignment.reset_turn()
        self._active_cancel_event = asyncio.Event()
        self.agent_state = AgentSpeechState.SPEAKING
        self.store.begin_assistant_turn(turn_id)

        first_tts_ms: float | None = None
        frame_ms = self.config.runtime.frame_duration_ms
        pace_start = time.perf_counter()
        pace_step = 0

        async def _drain_step() -> None:
            nonlocal pace_step
            frame = self.ring_buffer.read_frame(frame_ms)
            if not frame:
                return
            is_last = self.ring_buffer.available_bytes == 0
            await self.webrtc.send_outbound_pcm(
                frame,
                turn_id=turn_id,
                epoch=self._active_epoch,
                is_final=is_last,
            )
            await self.alignment.update_played_ms(self.ring_buffer.played_audio_ms)
            if stream_delay_ms > 0:
                pace_step += 1
                target_t = pace_start + (pace_step * stream_delay_ms) / 1000.0
                remaining = target_t - time.perf_counter()
                if remaining > 0:
                    await asyncio.sleep(remaining)

        async for chunk in self.tts.synthesize_stream(reply_text):
            if self._active_cancel_event.is_set():
                break
            if first_tts_ms is None:
                first_tts_ms = chunk.ttfb_ms
            self.store.append_speculative_tokens(chunk.word_alignments)

            # B-05 Backpressure: drain buffered frames if chunk exceeds remaining ring-buffer space
            while (
                not self._active_cancel_event.is_set()
                and len(chunk.pcm_s16le) > self.ring_buffer.free_bytes
                and self.ring_buffer.available_bytes > 0
            ):
                await _drain_step()

            if not self._active_cancel_event.is_set():
                self.ring_buffer.write_pcm(chunk.pcm_s16le, epoch=self._active_epoch)

            if stream_delay_ms > 0 and self.ring_buffer.available_bytes > 0:
                await _drain_step()

        # Drain remaining ring buffer frames unless cancelled by HARD_BARGE_IN
        while not self._active_cancel_event.is_set() and self.ring_buffer.available_bytes > 0:
            await _drain_step()

        if self._active_cancel_event.is_set():
            return self.store.snapshot()

        state = self.store.finalize_turn()
        if is_recovery:
            state = state.model_copy(update={"generation_state": GenerationState.RECOVERED})
        self.agent_state = AgentSpeechState.LISTENING

        # Mark primary active intent resolved and promote next queued pending intent if any
        for active in self.dag.active_intents():
            self.dag.resolve_intent(active.intent_id)
        await self.bus.publish(Plane.DATA, "telemetry.intent_dag", self.dag.snapshot())
        await self.bus.publish(Plane.FEEDBACK, "telemetry.dual_horizon", state)

        total_ms = (time.perf_counter_ns() - turn_t0_ns) / 1_000_000.0
        tts_ttfb = first_tts_ms if first_tts_ms is not None else 0.0
        turnaround_est = min(
            total_ms,
            self._last_latency.media_ingest_ms
            + self._last_latency.arbitration_ms
            + self._last_latency.streaming_asr_ms
            + dag_ms
            + ttft_ms
            + tts_ttfb,
        )
        self._last_latency = self._last_latency.model_copy(
            update={
                "turn_id": turn_id,
                "intent_dag_ms": round(dag_ms, 3),
                "llm_ttft_ms": round(ttft_ms, 3),
                "tts_ttfb_ms": round(tts_ttfb, 3),
                "total_turnaround_ms": round(turnaround_est, 3),
                "speculative_cache_hit": cache_hit,
                "timestamp_ms": int(time.time() * 1000),
            }
        )
        await self.bus.publish(Plane.FEEDBACK, "telemetry.latency", self._last_latency)
        await self.checkpoint.append_latency_sample(self.session_id, self._last_latency)
        return state


_SESSIONS: dict[str, CallingAgentSession] = {}
_SHARED_CHECKPOINT: RedisCheckpointStore | None = None

ACTIVE_SESSIONS_GAUGE = Gauge("fda_active_sessions", "Active full-duplex calling sessions")
TURNAROUND_HIST = Histogram("fda_turnaround_ms", "End-to-end conversational turnaround ms")
FLUSH_HIST = Histogram("fda_barge_in_flush_ms", "Audio ring-buffer flush duration ms")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _SHARED_CHECKPOINT
    cfg = load_agent_config()
    validate_runtime_secrets(
        secret=cfg.transport.livekit_api_secret,
        api_key=cfg.transport.livekit_api_key,
        livekit_url=cfg.transport.livekit_url,
        allowed_origins=parse_allowed_origins(),
    )
    _SHARED_CHECKPOINT = RedisCheckpointStore(
        redis_url=cfg.memory.redis_url,
        ttl_sec=cfg.memory.checkpoint_ttl_sec,
        enable_remote=cfg.memory.enable_remote_redis,
    )
    await _SHARED_CHECKPOINT.connect()
    yield
    for sess in list(_SESSIONS.values()):
        await sess.close()
    _SESSIONS.clear()
    if _SHARED_CHECKPOINT is not None:
        await _SHARED_CHECKPOINT.close()
        _SHARED_CHECKPOINT = None
    ACTIVE_SESSIONS_GAUGE.set(0)


app = FastAPI(
    title="Full-Duplex Multimodal Calling Agent Core",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=parse_allowed_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.get("/health")
async def health() -> dict[str, Any]:
    cfg = load_agent_config()
    return {
        "status": "ok",
        "execution_mode": cfg.runtime.execution_mode,
        "video_arbitration": cfg.runtime.enable_video_arbitration,
        "active_sessions": len(_SESSIONS),
        "livekit_sdk_installed": any(s.webrtc.livekit_available for s in _SESSIONS.values()),
    }


@app.get("/metrics")
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/auth/token")
async def issue_dev_token(session_id: str = Query(..., min_length=1)) -> dict[str, str]:
    if not is_development_env():
        raise HTTPException(
            status_code=403,
            detail="Development token issuance is strictly disabled outside ENV=development",
        )
    cfg = load_agent_config()
    token = issue_session_token(session_id=session_id, secret=cfg.transport.livekit_api_secret, ttl_sec=900)
    return {"token": token, "session_id": session_id}


@app.websocket("/ws/call/{session_id}")
async def websocket_call_endpoint(websocket: WebSocket, session_id: str) -> None:
    cfg = load_agent_config()
    token = websocket.query_params.get("token")
    if not token:
        auth_header = websocket.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()

    try:
        verify_session_token(
            token=token,
            secret=cfg.transport.livekit_api_secret,
            expected_session_id=session_id,
        )
    except ValueError as exc:
        logger.warning("ws_unauthorized_rejected", session_id=session_id, reason=str(exc))
        await websocket.close(code=4401, reason="Unauthorized")
        return

    await websocket.accept()
    session = CallingAgentSession(
        session_id=session_id or str(uuid.uuid4()),
        config=cfg,
        checkpoint_store=_SHARED_CHECKPOINT,
    )
    _SESSIONS[session.session_id] = session
    ACTIVE_SESSIONS_GAUGE.set(len(_SESSIONS))

    async def _send_text(msg: str) -> None:
        await websocket.send_text(msg)

    session.datachannel.register_sink("ws_client", _send_text)
    await session.start()

    try:
        # Hydrate connected UI immediately with empty DAG and DualHorizon baseline
        await session.datachannel.broadcast_model(session.dag.snapshot())
        await session.datachannel.broadcast_model(session.store.snapshot())

        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
                if not isinstance(msg, dict):
                    raise ValueError("WebSocket message must be a JSON object")
                msg_type = msg.get("type")

                if msg_type == "audio_frame":
                    pcm = base64.b64decode(msg["pcm_b64"])
                    await session.ingest_audio_frame(
                        pcm,
                        transcript_hint=msg.get("transcript_hint"),
                        timestamp_ms=msg.get("timestamp_ms"),
                    )
                elif msg_type == "playback_ack":
                    await session.alignment.on_client_playback_ack(float(msg.get("played_ms", 0.0)))
                elif msg_type == "video_frame":
                    import io
                    from PIL import Image

                    jpeg_bytes = base64.b64decode(msg["jpeg_b64"])
                    rgb = np.asarray(Image.open(io.BytesIO(jpeg_bytes)).convert("RGB"), dtype=np.uint8)
                    await session.ingest_video_frame(
                        rgb,
                        timestamp_ms=msg.get("timestamp_ms"),
                        speech_active=(session.agent_state == AgentSpeechState.SPEAKING),
                    )
                elif msg_type == "user_utterance":
                    session.submit_user_utterance(
                        utterance=str(msg.get("text", "")),
                        is_post_pause_continuation=bool(msg.get("is_post_pause", False)),
                        stream_delay_ms=float(msg.get("stream_delay_ms", 20.0)),
                    )
                elif msg_type == "confirm_tool":
                    result = await session.confirm_tool_execution(
                        intent_id=str(msg["intent_id"]),
                        approved=bool(msg.get("approved", False)),
                        confirmation_token=msg.get("confirmation_token"),
                    )
                    await websocket.send_text(
                        json.dumps({"event_type": "TOOL_CONFIRMATION_RESULT", "result": result})
                    )
                elif msg_type == "simulate_backchannel":
                    sr = session.config.runtime.sample_rate_hz
                    t = np.arange(int(sr * 0.02), dtype=np.float32) / sr
                    pcm = (np.sin(2 * np.pi * 170.0 * t) * 0.12 * 32767.0).astype(np.int16).tobytes()
                    session.agent_state = AgentSpeechState.SPEAKING
                    await session.ingest_audio_frame(pcm, transcript_hint=str(msg.get("text", "uh-huh")))
                elif msg_type == "simulate_barge_in":
                    target_played_ms = float(msg.get("played_ms", 1200.0))
                    epoch = session.ring_buffer.begin_turn("turn_live_barge_in")
                    session.store.begin_assistant_turn("turn_live_barge_in")
                    async for chunk in session.tts.synthesize_stream(
                        "I checked server alpha and its CPU utilization has been climbing steadily over the last ten minutes."
                    ):
                        session.store.append_speculative_tokens(chunk.word_alignments)
                        session.ring_buffer.write_pcm(chunk.pcm_s16le, epoch=epoch)
                    bytes_to_play = int(
                        (target_played_ms / 1000.0)
                        * session.ring_buffer.sample_rate_hz
                        * session.ring_buffer.bytes_per_sample
                    )
                    session.ring_buffer.read_pcm(bytes_to_play)
                    await session.alignment.update_played_ms(session.ring_buffer.played_audio_ms)
                    receipt, _ = await session.handle_hard_barge_in()
                    FLUSH_HIST.observe(receipt.flush_duration_ms)
                elif msg_type == "ping":
                    await websocket.send_text(json.dumps({"event_type": "PONG", "ts": int(time.time() * 1000)}))
                else:
                    await websocket.send_text(
                        json.dumps({"event_type": "ERROR", "code": "UNKNOWN_TYPE", "detail": f"Unsupported type: {msg_type}"})
                    )
            except (json.JSONDecodeError, KeyError, ValueError, binascii.Error) as exc:
                await websocket.send_text(
                    json.dumps({"event_type": "ERROR", "code": "INVALID_PAYLOAD", "detail": str(exc)})
                )
    except WebSocketDisconnect:
        logger.info("ws_client_disconnected", session_id=session.session_id)
    finally:
        session.datachannel.unregister_sink("ws_client")
        _SESSIONS.pop(session.session_id, None)
        ACTIVE_SESSIONS_GAUGE.set(len(_SESSIONS))
        await session.close()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("services.agent_core.main:app", host="0.0.0.0", port=8080, reload=False)
