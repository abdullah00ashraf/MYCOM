"""Main LiveKit Agent Worker, Three-Plane Session Orchestrator, and FastAPI/WS Gateway."""

from __future__ import annotations

import asyncio
import base64
import binascii
from collections import deque
from collections.abc import AsyncIterator, Callable
import hmac
import json
import os
import re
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

from pydantic import ValidationError

from services.agent_core.arbitrator.decision_fusion import DecisionFusion
from services.agent_core.arbitrator.eou_classifier import EOUClassifier
from services.agent_core.arbitrator.prosody_analyzer import ProsodyAnalyzer
from services.agent_core.arbitrator.vad_engine import VADEngine
from services.agent_core.arbitrator.visual_cues import VisualCueFeatures, VisualCuesExtractor
from services.agent_core.bot import (
    BotStateMachine,
    PersonaRegistry,
    ProactiveTimers,
    StreamingSpeechSanitizer,
    load_persona_registry,
    sanitize_for_speech,
    sensitivity_to_barge_threshold,
)
from services.agent_core.config import AgentConfig, load_agent_config
from services.agent_core.contracts.protocol_v2 import (
    AudioTtsChunkEvent,
    BotLifecycleState,
    ControlBargeInFlushEvent,
    ControlConfirmationRequiredEvent,
    ControlErrorEvent,
    IntentDagSnapshotEvent,
    ProtocolIntentNode,
    StreamedWord,
    TelemetryMetricsTickEvent,
    TranscriptRollbackAppliedEvent,
    TranscriptWordStreamEvent,
    parse_client_envelope,
)
from services.agent_core.event_bus import EventBus, Plane
from services.agent_core.memory.dual_horizon_store import DualHorizonStore
from services.agent_core.memory.intent_dag import IntentDAGManager
from services.agent_core.memory.intent_reconciler import IntentReconciler, is_actionable_utterance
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
    EpisodicIntentDAG,
    GenerationState,
    IntentNode,
    IntentStatus,
    LatencyTelemetry,
    SpeculativeToken,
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
from services.agent_core.synthesis.kokoro_engine import KokoroEngine, split_streaming_clauses
from services.agent_core.synthesis.opener_cache import CachedAudioClip, OpenerAudioCache
from services.agent_core.synthesis.prosodic_recovery import ProsodicRecoveryEngine
from services.agent_core.transport.audio_ring_buffer import AudioRingBuffer, FlushReceipt
from services.agent_core.transport.datachannel_sync import DataChannelSync
from services.agent_core.transport.video_sampler import VideoSampler
from services.agent_core.transport.webrtc_session import WebRTCSession

logger = structlog.get_logger(__name__)


def _to_v2_dag_snapshot(snapshot: EpisodicIntentDAG) -> IntentDagSnapshotEvent:
    nodes = [
        ProtocolIntentNode(
            intent_id=n.intent_id,
            utterance_span=n.utterance_span,
            status=n.status.value,  # type: ignore[arg-type]
            entities=dict(n.entities),
            updated_at_ms=n.timestamp_ms,
            superseded_by=n.superseded_by,
            depends_on=list(n.depends_on),
        )
        for n in snapshot.nodes
    ]
    active_node = next((n for n in snapshot.nodes if n.status == IntentStatus.ACTIVE), None)
    queued_count = sum(1 for n in snapshot.nodes if n.status == IntentStatus.PENDING)
    return IntentDagSnapshotEvent(
        nodes=nodes,
        active_intent_id=active_node.intent_id if active_node else None,
        queued_count=queued_count,
    )


def _tokens_to_streamed_words(
    tokens: list[SpeculativeToken],
    *,
    force_spoken: bool = False,
) -> list[StreamedWord]:
    words: list[StreamedWord] = []
    for tok in tokens:
        w = tok.word.strip()
        if not w:
            continue
        status = "spoken" if (force_spoken or tok.committed) else "speculative"
        words.append(
            StreamedWord(
                word=w,
                start_ms=tok.start_ms,
                end_ms=tok.end_ms,
                status=status,
            )
        )
    return words


def _text_to_streamed_words(text: str, *, status: str = "spoken") -> list[StreamedWord]:
    words: list[StreamedWord] = []
    cursor = 0.0
    for raw in text.split():
        w = raw.strip()
        if not w:
            continue
        words.append(StreamedWord(word=w, start_ms=cursor, end_ms=cursor + 120.0, status=status))  # type: ignore[arg-type]
        cursor += 120.0
    return words


def _raw_reply_to_display_words(text: str) -> list[StreamedWord]:
    """Splits final screen text into StreamedWord entries, keeping fenced code blocks intact."""
    words: list[StreamedWord] = []
    cursor = 0.0
    parts = re.split(r"(```[\s\S]*?```)", text.strip())
    for part in parts:
        chunk = part.strip()
        if not chunk:
            continue
        if chunk.startswith("```") and chunk.endswith("```"):
            words.append(StreamedWord(word=chunk, start_ms=cursor, end_ms=cursor + 120.0, status="spoken"))
            cursor += 120.0
        else:
            for raw in chunk.split():
                w = raw.strip()
                if not w:
                    continue
                words.append(StreamedWord(word=w, start_ms=cursor, end_ms=cursor + 120.0, status="spoken"))
                cursor += 120.0
    return words


def _decode_jpeg_to_rgb(jpeg_bytes: bytes) -> np.ndarray:
    import io
    from PIL import Image

    with Image.open(io.BytesIO(jpeg_bytes)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


_DANGLING_CLAUSE_WORDS = frozenset({"the", "a", "an", "to", "for", "of", "on", "in", "at", "with", "and", "or"})
_ASR_BLANK_TAGS = frozenset({"", ".", "..", "...", "-", "[blank_audio]", "[inaudible]", "[silence]", "(silence)"})


def _clean_asr_text(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.lower() in _ASR_BLANK_TAGS:
        return ""
    if cleaned and all(ch in ".,!?;:-–—()[] " for ch in cleaned):
        return ""
    return cleaned


async def _iter_streaming_clauses(
    token_iter: AsyncIterator[str],
    *,
    first_clause_max_words: int,
    clause_max_words: int,
    cancel_event: asyncio.Event | None = None,
    on_first_token: Callable[[], None] | None = None,
    raw_collector: list[str] | None = None,
) -> AsyncIterator[str]:
    sanitizer = StreamingSpeechSanitizer()
    buf = ""
    clause_idx = 0
    seen_first = False

    def _pop_ready(force_all: bool = False) -> list[str]:
        nonlocal buf, clause_idx
        emitted: list[str] = []
        while buf.strip():
            ends_ws = buf[-1].isspace()
            matches = list(re.finditer(r"\S+", buf))
            if not matches:
                buf = ""
                break
            if force_all:
                emitted.append(buf.strip())
                buf = ""
                clause_idx += 1
                break
            usable = matches if (ends_ws or matches[-1].group(0).endswith((".", "?", "!"))) else matches[:-1]
            if not usable:
                break
            budget = max(2, first_clause_max_words if clause_idx == 0 else clause_max_words)
            cut_pos: int | None = None
            for wi, m in enumerate(usable, start=1):
                token_str = m.group(0)
                if wi >= 2 and token_str.endswith((",", "—", "--", ":", ";", ".", "?", "!")):
                    cut_pos = m.end()
                    break
                if wi >= budget:
                    core = token_str.rstrip(".,!?;:—-\"'").lower()
                    if core not in _DANGLING_CLAUSE_WORDS or wi >= budget + 2:
                        cut_pos = m.end()
                        break
            if cut_pos is None:
                break
            piece = buf[:cut_pos].strip()
            buf = buf[cut_pos:].lstrip()
            if piece:
                emitted.append(piece)
                clause_idx += 1
        return emitted

    async for tok in token_iter:
        if cancel_event is not None and cancel_event.is_set():
            return
        if not seen_first and tok:
            seen_first = True
            if on_first_token is not None:
                on_first_token()
        if raw_collector is not None and tok:
            raw_collector.append(tok)
        cleaned = sanitizer.push(tok)
        if cleaned:
            buf += cleaned
            for piece in _pop_ready(force_all=False):
                yield piece

    if cancel_event is not None and cancel_event.is_set():
        return
    tail = sanitizer.flush()
    if tail:
        buf += tail
    for piece in _pop_ready(force_all=True):
        yield piece


class CallingAgentSession:
    """Self-contained full-duplex calling session unifying Layers 1 through 5."""

    def __init__(
        self,
        session_id: str,
        config: AgentConfig | None = None,
        use_remote_llm: bool | None = None,
        use_remote_redis: bool | None = None,
        checkpoint_store: RedisCheckpointStore | None = None,
        protocol_version: str = "v1",
        opener_cache: OpenerAudioCache | None = None,
        shared_tts: KokoroEngine | None = None,
        shared_asr_model: Any | None = None,
    ) -> None:
        self.session_id = session_id
        self.config = config or load_agent_config()
        self.protocol_version = protocol_version if protocol_version == "v2" else "v1"
        self.opener_cache = opener_cache or OpenerAudioCache()
        self._owns_opener_cache = opener_cache is None

        resolved_remote_llm = self.config.reasoning.use_remote_llm if use_remote_llm is None else use_remote_llm
        resolved_remote_redis = (
            self.config.memory.enable_remote_redis if use_remote_redis is None else use_remote_redis
        )

        self.bus = EventBus()
        self.personas: PersonaRegistry = load_persona_registry()
        self.bot_fsm = BotStateMachine(
            event_bus=self.bus,
            registry=self.personas,
            persona_id=self.config.runtime.default_persona_id,
        )
        self.timers = ProactiveTimers()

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
        self.datachannel = DataChannelSync(self.bus, protocol_version=self.protocol_version)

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
        self.fusion.settings.interrupt_score.theta_hard_barge_in = sensitivity_to_barge_threshold(
            self.bot_fsm.persona.interruption_sensitivity
        )

        # Layer 3A Perception
        self.asr = WhisperStreamingASR(
            sample_rate_hz=self.config.runtime.sample_rate_hz,
            load_model=(self.config.runtime.enable_live_asr_load and shared_asr_model is None),
            shared_model=shared_asr_model,
            cpu_threads=min(4, max(1, int(os.getenv("INFERENCE_NUM_THREADS", "2") or "2"))),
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
            timeout_ms=self.config.reasoning.reconciler_timeout_ms,
        )
        self.checkpoint = checkpoint_store or RedisCheckpointStore(
            redis_url=self.config.memory.redis_url,
            ttl_sec=self.config.memory.checkpoint_ttl_sec,
            enable_remote=resolved_remote_redis,
        )

        # Layer 3B Reasoning
        self.llm = StreamingLLMClient(
            base_url=os.getenv("VLLM_BASE_URL") or self.config.reasoning.primary_url,
            model=self.config.reasoning.primary_model,
            timeout_sec=self.config.reasoning.llm_timeout_sec,
            max_tokens=self.config.reasoning.max_tokens,
            temperature=self.config.reasoning.temperature,
            use_remote=resolved_remote_llm,
            api_key=os.getenv("LLM_API_KEY"),
        )
        self.prompt_assembler = PromptAssembler()
        self.speculative = SpeculativeManager(
            llm_client=self.llm,
            prompt_assembler=self.prompt_assembler,
            enabled=self.config.reasoning.speculative_prefetch_enabled,
        )
        self.tools = ToolExecutor()

        # Layer 5 Synthesis (reuse pre-compiled OpenVINO weights cleanly when available)
        self.tts = KokoroEngine(
            voice=self.bot_fsm.persona.voice_id,
            sample_rate_hz=self.config.runtime.outbound_sample_rate_hz,
            clause_chunk_min_chars=12,
            first_clause_max_words=self.config.runtime.tts_first_clause_max_words,
            clause_max_words=self.config.runtime.tts_clause_max_words,
            load_pipeline=False if shared_tts is not None else self.config.runtime.enable_live_tts_load,
            accelerator=self.config.runtime.tts_accelerator,
            ov_device=self.config.runtime.tts_ov_device,
        )
        if shared_tts is not None:
            if not self.tts.share_compiled_from(shared_tts) and self.config.runtime.enable_live_tts_load:
                self.tts = KokoroEngine(
                    voice=self.bot_fsm.persona.voice_id,
                    sample_rate_hz=self.config.runtime.outbound_sample_rate_hz,
                    clause_chunk_min_chars=12,
                    first_clause_max_words=self.config.runtime.tts_first_clause_max_words,
                    clause_max_words=self.config.runtime.tts_clause_max_words,
                    load_pipeline=True,
                    accelerator=self.config.runtime.tts_accelerator,
                    ov_device=self.config.runtime.tts_ov_device,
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
        self._active_producer_task: asyncio.Task[None] | None = None
        self.last_cached_opener_ttfa_ms: float | None = None
        self.last_dynamic_clause1_ttfa_ms: float | None = None
        self._partial_transcript_buf: str = ""
        self._pre_pause_partial: str = ""
        self._asr_finalized_for_pause: bool = False
        self._asr_preroll: deque[bytes] = deque(maxlen=12)
        self._asr_speech_active: bool = False
        self._asr_stream_turn_id: str | None = None
        self._last_emitted_user_partial: str = ""
        self._asr_decode_task: asyncio.Task[None] | None = None
        self._pending_final_asr: bool = False
        self._utterance_gen: int = 0
        self._latest_vad_result: Any | None = None
        self._latest_prosody_result: Any | None = None
        self._latest_visual: VisualCueFeatures | None = None
        self._last_decision: TurnArbitrationDecision | None = None
        self._last_latency = LatencyTelemetry(timestamp_ms=int(time.time() * 1000))
        self._muted = False
        self._call_active = False
        self._last_metrics_tick_ms = 0.0
        self._latest_vad_prob = 0.0
        self._latest_eou_score = 0.0
        self._latest_interrupt_score = 0.0
        self._ws_rtt_ms = 0.0
        self._bot_playback_ended_at_mono = 0.0
        self._last_bot_output_rms = 0.0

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
        self._call_active = False
        await self.timers.cancel_all()
        if self._owns_opener_cache:
            await self.opener_cache.cancel_warmup()
        if self._asr_decode_task is not None and not self._asr_decode_task.done():
            self._asr_decode_task.cancel()
            try:
                await self._asr_decode_task
            except asyncio.CancelledError:
                pass
            self._asr_decode_task = None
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
        await self.reconciler.close()
        await self.llm.close()
        await self.checkpoint.close()
        self.tts.close()
        self.visual_cues.close()
        self.datachannel.detach()
        await self.bus.stop()

    async def _publish_v2_dag_snapshot(self) -> None:
        await self.bus.publish_immediate(Plane.DATA, "v2.intent.dag_snapshot", _to_v2_dag_snapshot(self.dag.snapshot()))

    async def _maybe_emit_metrics_tick(self, force: bool = False) -> None:
        if self.protocol_version != "v2":
            return
        now_ms = time.monotonic() * 1000.0
        if not force and (now_ms - self._last_metrics_tick_ms) < 250.0:
            return
        self._last_metrics_tick_ms = now_ms

        fill_ms = (
            (self.ring_buffer.available_bytes / max(1, self.ring_buffer.bytes_per_sample))
            / max(1, self.ring_buffer.sample_rate_hz)
        ) * 1000.0
        ice_state = (
            "connected"
            if (self.webrtc._livekit_room is not None and self.webrtc.is_connected)
            else ("local_ws" if self.webrtc.is_connected else "disconnected")
        )
        tick = TelemetryMetricsTickEvent(
            vad_prob=round(max(0.0, min(1.0, self._latest_vad_prob)), 4),
            eou_score=round(self._latest_eou_score, 4),
            interrupt_score=round(self._latest_interrupt_score, 4),
            lip_aperture=round(self._latest_visual.lip_aperture_ratio, 4) if self._latest_visual else 0.0,
            gaze_aversion=round(1.0 if (self._latest_visual and self._latest_visual.gaze_averted) else 0.0, 4),
            ring_buffer_fill_ms=round(fill_ms, 2),
            ttfa_ms=round(self.tts.last_ttfa_ms or self._last_latency.tts_ttfb_ms, 2),
            rtf=round(self.tts.last_rtf, 3),
            ice_state=ice_state,
            ws_rtt_ms=round(self._ws_rtt_ms, 2),
        )
        await self.bus.publish_immediate(Plane.FEEDBACK, "v2.telemetry.metrics_tick", tick)

    def _arm_silence_watchdog_if_active(self) -> None:
        if not self._call_active or self.protocol_version != "v2":
            return

        async def _on_checkin() -> None:
            if not self._call_active or self.agent_state == AgentSpeechState.SPEAKING:
                return
            pending = next(
                (n.utterance_span for n in self.dag.snapshot().nodes if n.status == IntentStatus.PENDING),
                "anything else",
            )
            msg = self.bot_fsm.persona.silence_checkin_text.replace("{pending_topic}", pending[:40])
            await self._synthesize_and_stream(
                reply_text=msg,
                turn_t0_ns=time.perf_counter_ns(),
                dag_ms=0.0,
                ttft_ms=0.1,
                cache_hit=False,
                is_recovery=False,
                is_greeting=False,
            )

        async def _on_wrapup() -> None:
            if not self._call_active or self.agent_state == AgentSpeechState.SPEAKING:
                return
            await self._synthesize_and_stream(
                reply_text=self.bot_fsm.persona.wrap_up_text,
                turn_t0_ns=time.perf_counter_ns(),
                dag_ms=0.0,
                ttft_ms=0.1,
                cache_hit=False,
                is_recovery=False,
                is_greeting=False,
            )
            await self.bot_fsm.transition("IDLE", "silence_wrap_up")

        self.timers.start_silence_watchdog(
            lambda: self._call_active and self.agent_state != AgentSpeechState.SPEAKING,
            _on_checkin,
            _on_wrapup,
        )

    async def start_call_v2(self, background_tts: bool = True) -> DualHorizonState:
        self._call_active = True
        self._muted = False
        await self.bot_fsm.transition("GREETING", "call_started", turn_id="turn_greet", audio_rms=0.16)
        await self._publish_v2_dag_snapshot()
        await self._maybe_emit_metrics_tick(force=True)
        persona = self.bot_fsm.persona
        cached_greeting = self.opener_cache.get(f"greeting_{persona.persona_id}", persona.voice_id)
        greeting = self.bot_fsm.greeting_line()
        coro = self._synthesize_and_stream(
            reply_text="" if cached_greeting is not None else greeting,
            turn_t0_ns=time.perf_counter_ns(),
            dag_ms=0.0,
            ttft_ms=0.1,
            cache_hit=False,
            is_recovery=False,
            stream_delay_ms=10.0,
            is_greeting=True,
            opener_clip=cached_greeting,
        )
        if background_tts:
            await self.cancel_active_response()
            self.agent_state = AgentSpeechState.SPEAKING
            self._active_generation_task = asyncio.create_task(coro, name="bot-greeting-turn")
            return self.store.snapshot()
        return await coro

    async def end_call_v2(self) -> None:
        self._call_active = False
        await self.timers.cancel_all()
        await self.cancel_active_response()
        await self.speculative.cancel_prefetch()
        await self.bot_fsm.transition("IDLE", "call_ended")

    async def apply_bot_config_v2(
        self,
        persona_id: str | None = None,
        voice_id: str | None = None,
        verbosity: str | None = None,
        interruption_sensitivity: str | None = None,
    ) -> None:
        target_id = persona_id or self.bot_fsm.persona.persona_id
        updated = self.bot_fsm.set_persona(
            target_id,
            voice_id=voice_id,
            verbosity=verbosity,
            interruption_sensitivity=interruption_sensitivity,
        )
        self.tts.set_voice(updated.voice_id)
        if updated.verbosity == "concise":
            self.llm.max_tokens = min(self.config.reasoning.max_tokens, 240)
        elif updated.verbosity == "detailed":
            self.llm.max_tokens = max(self.config.reasoning.max_tokens, 560)
        else:
            self.llm.max_tokens = max(self.config.reasoning.max_tokens, 340)
        self.fusion.settings.interrupt_score.theta_hard_barge_in = sensitivity_to_barge_threshold(
            updated.interruption_sensitivity
        )
        await self.bot_fsm.transition(
            self.bot_fsm.state,
            f"config_updated:{updated.persona_id}",
            turn_id=self._active_turn_id or "",
        )

    async def confirm_tool_execution_by_token(
        self,
        confirmation_token: str,
        approved: bool,
        stream_delay_ms: float = 0.0,
    ) -> Any:
        matched_intent_id: str | None = None
        for intent_id, payload in list(self._pending_confirmations.items()):
            expected = str(payload.get("confirmation_token", ""))
            if hmac.compare_digest(expected, confirmation_token):
                expires_at = float(payload.get("expires_at_ms", 0.0) or 0.0)
                if expires_at > 0.0 and (time.time() * 1000.0) > expires_at:
                    self._pending_confirmations.pop(intent_id, None)
                    raise ValueError("Confirmation token expired")
                matched_intent_id = intent_id
                break
        if matched_intent_id is None:
            raise ValueError("Unknown or expired confirmation_token")

        self._active_cancel_event.set()
        await self.webrtc.flush_outbound_on_barge_in()
        await self.cancel_active_response()

        async with self._turn_lock:
            # Re-assert cancellation inside _turn_lock in case the confirmation prompt task
            # was scheduled between publishing v2.control.confirmation_required and lock handoff.
            self._active_cancel_event.set()
            await self.webrtc.flush_outbound_on_barge_in()
            await self.cancel_active_response()
            res = await self.confirm_tool_execution(
                intent_id=matched_intent_id,
                approved=approved,
                confirmation_token=confirmation_token,
            )
            self.dag.resolve_intent(matched_intent_id)
            await self._publish_v2_dag_snapshot()

            if self.protocol_version == "v2":
                summary = f"Approved: {res}" if approved else "Deployment cancelled safely."
                await self._synthesize_and_stream(
                    reply_text=sanitize_for_speech(summary),
                    turn_t0_ns=time.perf_counter_ns(),
                    dag_ms=0.0,
                    ttft_ms=0.1,
                    cache_hit=False,
                    is_recovery=False,
                    stream_delay_ms=stream_delay_ms,
                )
            return res

    def submit_tool_confirmation(
        self,
        confirmation_token: str,
        approved: bool,
        stream_delay_ms: float = 20.0,
    ) -> asyncio.Task[Any]:
        """Executes out-of-band tool approval asynchronously without blocking the WS loop."""
        async def _run() -> Any:
            try:
                return await self.confirm_tool_execution_by_token(
                    confirmation_token=confirmation_token,
                    approved=approved,
                    stream_delay_ms=stream_delay_ms,
                )
            except ValueError as exc:
                await self.bus.publish_immediate(
                    Plane.CONTROL,
                    "v2.control.error",
                    ControlErrorEvent(code="INVALID_PAYLOAD", detail=str(exc)),
                )
                return None

        task = asyncio.create_task(_run(), name=f"tool-confirm-{self._turn_seq + 1}")
        self._background_tasks.add(task)

        def _on_done(done_task: asyncio.Task[Any]) -> None:
            self._background_tasks.discard(done_task)
            if not done_task.cancelled():
                exc = done_task.exception()
                if exc is not None:
                    logger.exception("background_tool_confirmation_failed", error=str(exc))

        task.add_done_callback(_on_done)
        return task

    def _reset_asr_turn_state(self) -> None:
        self._partial_transcript_buf = ""
        self._pre_pause_partial = ""
        self._asr_finalized_for_pause = False
        self._asr_speech_active = False
        self._asr_stream_turn_id = None
        self._last_emitted_user_partial = ""
        self._pending_final_asr = False
        self._asr_preroll.clear()
        self.asr.reset()

    def submit_user_utterance(
        self,
        utterance: str,
        timestamp_ms: int | None = None,
        is_post_pause_continuation: bool = False,
        stream_delay_ms: float = 20.0,
        pre_turn_id: str | None = None,
    ) -> asyncio.Task[DualHorizonState]:
        """Schedules user utterance handling on a supervised background task so WS never blocks."""
        self._utterance_gen += 1
        my_gen = self._utterance_gen
        # Preempt any in-flight LLM stream / TTS playback immediately before waiting on _turn_lock
        self._active_cancel_event.set()
        if pre_turn_id:
            reserved_turn_id = pre_turn_id
        else:
            self._turn_seq += 1
            reserved_turn_id = f"user_{self._turn_seq:04d}"

        async def _run() -> DualHorizonState:
            if self.protocol_version == "v2":
                user_words = _text_to_streamed_words(utterance, status="spoken")
                if user_words:
                    await self.bus.publish_immediate(
                        Plane.DATA,
                        "v2.transcript.word_stream",
                        TranscriptWordStreamEvent(
                            turn_id=reserved_turn_id,
                            speaker="user",
                            words=user_words,
                            is_final=True,
                        ),
                    )
            return await self.process_user_utterance(
                utterance=utterance,
                timestamp_ms=timestamp_ms,
                is_post_pause_continuation=is_post_pause_continuation,
                stream_delay_ms=stream_delay_ms,
                background_tts=True,
                user_turn_id_override=reserved_turn_id,
                pre_emitted_user_transcript=True,
                expected_gen=my_gen,
            )

        task = asyncio.create_task(_run(), name=f"user-turn-{self._turn_seq}")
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
        if self._active_producer_task is not None and not self._active_producer_task.done():
            self._active_producer_task.cancel()
            try:
                await self._active_producer_task
            except asyncio.CancelledError:
                pass
            self._active_producer_task = None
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
        self.timers.cancel_ttft_watchdog()
        self.timers.cancel_silence_watchdog()
        self._active_cancel_event.set()
        prior_tokens = list(self.store.snapshot().speculative_tokens)
        active_turn = self._active_turn_id or "turn_barge_in"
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

        self._asr_finalized_for_pause = False
        self._asr_speech_active = False
        self._asr_stream_turn_id = None
        self._last_emitted_user_partial = ""
        self._pending_final_asr = False
        self._asr_preroll.clear()
        self._partial_transcript_buf = ""
        self.asr.reset()
        dh_state = await self.rollback.rollback_on_interrupt(
            played_audio_ms=played_ms,
            apply_jitter_compensation=apply_jitter,
            now_monotonic=now_monotonic,
        )
        self.agent_state = AgentSpeechState.LISTENING
        dropped_suffix = " ".join(dh_state.rolled_back_words).strip()
        self.bot_fsm.record_barge_in_rollback(
            dh_state.committed_transcript_after_rollback,
            dropped_suffix,
        )

        # Track 0/1 v2 events (safe: DataChannelSync drops v2 topics in legacy v1 sessions)
        has_streamed_words = bool(prior_tokens or dh_state.speculative_tokens)
        await self.bus.publish_immediate(
            Plane.CONTROL,
            "v2.control.barge_in_flush",
            ControlBargeInFlushEvent(
                turn_id=active_turn,
                epoch=receipt.new_epoch,
                reason="hard_barge_in",
                flush_ms=round(receipt.flush_duration_ms, 3),
            ),
        )
        if has_streamed_words:
            source_toks = dh_state.speculative_tokens or prior_tokens
            word_states = [
                StreamedWord(
                    word=tok.word,
                    start_ms=tok.start_ms,
                    end_ms=tok.end_ms,
                    status="spoken" if tok.committed else "rolled_back",
                )
                for tok in source_toks
                if tok.word.strip()
            ]
            if word_states:
                await self.bus.publish_immediate(
                    Plane.DATA,
                    "v2.transcript.word_stream",
                    TranscriptWordStreamEvent(
                        turn_id=active_turn,
                        speaker="bot",
                        words=word_states,
                        is_final=True,
                    ),
                )
            await self.bus.publish_immediate(
                Plane.DATA,
                "v2.transcript.rollback_applied",
                TranscriptRollbackAppliedEvent(
                    turn_id=active_turn,
                    interrupted_at_ms=round(played_ms, 2),
                    committed_text=dh_state.committed_transcript_after_rollback,
                    dropped_unspoken_text=dropped_suffix,
                    flush_ms=round(receipt.flush_duration_ms, 3),
                ),
            )
            await self.bot_fsm.transition(
                "RECOVERING_BARGE_IN",
                "hard_barge_in",
                turn_id=active_turn,
                audio_rms=0.0,
            )
        else:
            await self.bot_fsm.transition(
                "LISTENING",
                "pre_stream_preempt",
                turn_id=active_turn,
                audio_rms=0.0,
            )

        self._last_latency = self._last_latency.model_copy(
            update={
                "barge_in_flush_ms": round(receipt.flush_duration_ms, 3),
                "timestamp_ms": int(time.time() * 1000),
            }
        )
        await self.bus.publish(Plane.FEEDBACK, "telemetry.latency", self._last_latency)
        await self._maybe_emit_metrics_tick(force=True)
        return receipt, dh_state

    def _spawn_asr_decode(
        self,
        *,
        is_final: bool,
        timestamp_ms: int,
        media_ingest_ms: float,
        arb_ms: float,
    ) -> asyncio.Task[None]:
        async def _worker() -> None:
            asr_t0 = time.perf_counter_ns()
            upd = await self.asr.transcribe_chunk(b"", is_final=is_final)
            asr_ms = (time.perf_counter_ns() - asr_t0) / 1_000_000.0
            cleaned = _clean_asr_text(upd.full_text)
            if cleaned:
                self._partial_transcript_buf = cleaned
                if (
                    self.protocol_version == "v2"
                    and self._asr_stream_turn_id
                    and (cleaned != self._last_emitted_user_partial or is_final)
                ):
                    self._last_emitted_user_partial = cleaned
                    words = _text_to_streamed_words(
                        cleaned,
                        status="spoken" if is_final else "speculative",
                    )
                    if words:
                        await self.bus.publish_immediate(
                            Plane.DATA,
                            "v2.transcript.word_stream",
                            TranscriptWordStreamEvent(
                                turn_id=self._asr_stream_turn_id,
                                speaker="user",
                                words=words,
                                is_final=is_final,
                            ),
                        )
            elif is_final:
                if (
                    self.protocol_version == "v2"
                    and self._asr_stream_turn_id
                    and self._last_emitted_user_partial
                ):
                    await self.bus.publish_immediate(
                        Plane.DATA,
                        "v2.transcript.word_stream",
                        TranscriptWordStreamEvent(
                            turn_id=self._asr_stream_turn_id,
                            speaker="user",
                            words=[],
                            is_final=True,
                        ),
                    )
                self._reset_asr_turn_state()
                return

            vad_now = self._latest_vad_result
            pros_now = self._latest_prosody_result
            if vad_now is not None and pros_now is not None and self._partial_transcript_buf:
                eval_t0 = time.perf_counter_ns()
                dec = self.fusion.evaluate(
                    agent_state=self.agent_state,
                    vad=vad_now,
                    prosody=pros_now,
                    visual=self._latest_visual,
                    transcript=self._partial_transcript_buf,
                    timestamp_ms=timestamp_ms,
                )
                eval_ms = (time.perf_counter_ns() - eval_t0) / 1_000_000.0
                if dec is not None:
                    self._last_decision = dec
                    self._latest_eou_score = dec.signals.eou_semantic_prob
                    self._latest_interrupt_score = dec.signals.interrupt_score
                    await self.bus.publish(Plane.CONTROL, "telemetry.arbitration", dec)
                    await self._dispatch_decision(dec, media_ingest_ms, arb_ms + eval_ms, asr_ms)

            if self._pending_final_asr and self._partial_transcript_buf == "" and self.asr.has_audio:
                self._pending_final_asr = False
                self._asr_finalized_for_pause = True
                self._asr_decode_task = self._spawn_asr_decode(
                    is_final=True,
                    timestamp_ms=int(time.time() * 1000),
                    media_ingest_ms=media_ingest_ms,
                    arb_ms=arb_ms,
                )
            elif self._pending_final_asr and self._asr_speech_active and self.asr.has_audio:
                self._pending_final_asr = False
                self._asr_finalized_for_pause = True
                self._asr_decode_task = self._spawn_asr_decode(
                    is_final=True,
                    timestamp_ms=int(time.time() * 1000),
                    media_ingest_ms=media_ingest_ms,
                    arb_ms=arb_ms,
                )

        task = asyncio.create_task(_worker(), name=f"asr-decode-{'final' if is_final else 'partial'}")

        def _on_done(done_task: asyncio.Task[None]) -> None:
            if not done_task.cancelled():
                exc = done_task.exception()
                if exc is not None:
                    logger.warning("asr_decode_worker_error", error=str(exc))

        task.add_done_callback(_on_done)
        self._asr_decode_task = task
        return task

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
        self._latest_vad_prob = vad_res.vad_prob
        self._latest_vad_result = vad_res
        if vad_res.is_speech:
            self.timers.cancel_silence_watchdog()
            self._asr_finalized_for_pause = False
        prosody_res = self.prosody.analyze_pcm(pcm_s16le)
        self._latest_prosody_result = prosody_res
        media_ingest_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

        if self.config.runtime.execution_mode == "omni":
            self.omni_encoder.append_audio(pcm_s16le)
        asr_t0 = time.perf_counter_ns()
        if transcript_hint is not None or not self.asr.model_loaded:
            if transcript_hint is not None:
                asr_update = self.asr.feed_external_hypothesis(transcript_hint)
                self._partial_transcript_buf = asr_update.full_text
            else:
                asr_update = await self.asr.transcribe_chunk(pcm_s16le, is_final=False)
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
                self._latest_eou_score = decision.signals.eou_semantic_prob
                self._latest_interrupt_score = decision.signals.interrupt_score
                await self.bus.publish(Plane.CONTROL, "telemetry.arbitration", decision)
                await self._dispatch_decision(decision, media_ingest_ms, arb_ms, asr_ms)

            await self._maybe_emit_metrics_tick()
            return decision

        # Live ASR path: gate Whisper strictly on VAD-active speech + 240ms pre-roll and decode off the WS loop.
        # Apply acoustic echo-tail suppression during/right after bot playback so speaker bleed cannot trigger hallucinations.
        in_echo_tail = (
            self.agent_state == AgentSpeechState.SPEAKING
            or (
                self._bot_playback_ended_at_mono > 0.0
                and (time.monotonic() - self._bot_playback_ended_at_mono) < 0.45
            )
        )
        echo_gate_rms = max(0.028, self._last_bot_output_rms * 0.25) if in_echo_tail else 0.0
        asr_speech_ok = vad_res.is_speech and (not in_echo_tail or prosody_res.rms_energy >= echo_gate_rms)

        if asr_speech_ok:
            if not self._asr_speech_active:
                self._asr_speech_active = True
                self._asr_finalized_for_pause = False
                if self.protocol_version == "v2" and self._asr_stream_turn_id is None:
                    self._turn_seq += 1
                    self._asr_stream_turn_id = f"user_{self._turn_seq:04d}"
                    self._last_emitted_user_partial = ""
                for pre_chunk in self._asr_preroll:
                    self.asr.append_pcm_only(pre_chunk)
                self._asr_preroll.clear()
            self.asr.append_pcm_only(pcm_s16le)
        elif self._asr_speech_active:
            if vad_res.silence_duration_ms <= (self.config.arbitrator.eot_score.min_pause_eval_ms + 320.0):
                self.asr.append_pcm_only(pcm_s16le)
        else:
            self._asr_preroll.append(pcm_s16le)

        asr_ms = (time.perf_counter_ns() - asr_t0) / 1_000_000.0
        decision: TurnArbitrationDecision | None = None
        if asr_speech_ok or self._partial_transcript_buf or (
            self._latest_visual is not None and self._latest_visual.head_nod_detected
        ):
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
                self._latest_eou_score = decision.signals.eou_semantic_prob
                self._latest_interrupt_score = decision.signals.interrupt_score
                await self.bus.publish(Plane.CONTROL, "telemetry.arbitration", decision)
                await self._dispatch_decision(decision, media_ingest_ms, arb_ms, asr_ms)
        else:
            arb_ms = 0.0

        if self._asr_speech_active and (decision is None or decision.action_directive != ActionDirective.PROMOTE_SPECULATIVE_STREAM):
            should_finalize_asr = (
                not self._asr_finalized_for_pause
                and self.agent_state != AgentSpeechState.SPEAKING
                and not vad_res.is_speech
                and vad_res.silence_duration_ms >= self.config.arbitrator.eot_score.min_pause_eval_ms
                and self.asr.has_audio
            )
            if should_finalize_asr:
                self._asr_finalized_for_pause = True
                if self._asr_decode_task is not None and not self._asr_decode_task.done():
                    self._pending_final_asr = True
                else:
                    self._spawn_asr_decode(
                        is_final=True,
                        timestamp_ms=ts,
                        media_ingest_ms=media_ingest_ms,
                        arb_ms=arb_ms,
                    )
            elif (
                asr_speech_ok
                and (self.agent_state != AgentSpeechState.SPEAKING or vad_res.speech_duration_ms >= 240.0)
                and self.asr.ready_for_partial_decode()
                and (self._asr_decode_task is None or self._asr_decode_task.done())
            ):
                self._spawn_asr_decode(
                    is_final=False,
                    timestamp_ms=ts,
                    media_ingest_ms=media_ingest_ms,
                    arb_ms=arb_ms,
                )

        await self._maybe_emit_metrics_tick()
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
        user_turn_id_override: str | None = None,
        pre_emitted_user_transcript: bool = False,
        expected_gen: int | None = None,
    ) -> DualHorizonState:
        """Executes end-to-end Intent DAG reconciliation, reasoning, and aligned TTS synthesis."""
        async with self._turn_lock:
            if expected_gen is not None and self._utterance_gen != expected_gen:
                return self.store.snapshot()

            # Atomic D-02 guard: if an assistant turn is still active, roll it back cleanly first
            if self.agent_state == AgentSpeechState.SPEAKING or (
                self._active_generation_task is not None and not self._active_generation_task.done()
            ):
                await self.handle_hard_barge_in()
            else:
                await self.cancel_active_response()

            turn_cancel = asyncio.Event()
            self._active_cancel_event = turn_cancel

            ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
            turn_t0 = time.perf_counter_ns()
            self.timers.cancel_silence_watchdog()

            if user_turn_id_override:
                user_turn_id = user_turn_id_override
            else:
                self._turn_seq += 1
                user_turn_id = f"user_{self._turn_seq:04d}"

            if not pre_emitted_user_transcript:
                user_words = _text_to_streamed_words(utterance)
                if user_words:
                    await self.bus.publish_immediate(
                        Plane.DATA,
                        "v2.transcript.word_stream",
                        TranscriptWordStreamEvent(
                            turn_id=user_turn_id,
                            speaker="user",
                            words=user_words,
                            is_final=True,
                        ),
                    )

            # Check 6-second prosodic recovery cache first ("sorry, go ahead" / "sorry, keep going")
            recovered_text = self.recovery.attempt_recovery(self.store, utterance)
            if recovered_text is not None:
                await self.bot_fsm.transition(
                    "SPEAKING",
                    "prosodic_recovery_resume",
                    turn_id=user_turn_id,
                )
                coro = self._synthesize_and_stream(
                    reply_text=sanitize_for_speech(recovered_text),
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

            await self.bot_fsm.transition(
                "THINKING",
                "reconciling_intent_dag",
                turn_id=user_turn_id,
            )

            # Reconcile Intent DAG ONLY for actionable tasks, domain entities, stacking, or pause pivots
            actionable = is_actionable_utterance(utterance, self.dag, is_post_pause_continuation)
            if actionable:
                reconcile_results = await self.reconciler.reconcile(
                    dag=self.dag,
                    previous_partial=self._pre_pause_partial if is_post_pause_continuation else "",
                    new_utterance=utterance,
                    timestamp_ms=ts,
                )
            else:
                reconcile_results = []
            self._reset_asr_turn_state()

            dag_ms = sum(r.latency_ms for r in reconcile_results)
            for res in reconcile_results:
                for cancelled_id in res.cancelled_intent_ids:
                    await self.tools.cancel_intent_tool(cancelled_id)

            # Trigger active intent diagnostic tool if applicable (gate privileged side-effect tools)
            awaiting_confirmation = False
            confirmation_prompts: list[str] = []
            for active_node in (self.dag.active_intents() if actionable else []):
                action = active_node.entities.get("action")
                if action in {"deploy"}:
                    awaiting_confirmation = True
                    conf_token = secrets.token_urlsafe(16)
                    expires_at_ms = int((time.time() + 120.0) * 1000.0)
                    sanitized_args = {k: str(v) for k, v in active_node.entities.items()}
                    human_summary = (
                        f"Approve {action} action"
                        + (f" targeting {sanitized_args['environment']}" if "environment" in sanitized_args else "")
                    )
                    self._pending_confirmations[active_node.intent_id] = {
                        "tool_name": action,
                        "entities": dict(active_node.entities),
                        "confirmation_token": conf_token,
                        "expires_at_ms": expires_at_ms,
                    }
                    confirmation_prompts.append(
                        self.bot_fsm.confirmation_spoken_prompt(action, active_node.entities)
                    )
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
                    await self.bus.publish_immediate(
                        Plane.CONTROL,
                        "v2.control.confirmation_required",
                        ControlConfirmationRequiredEvent(
                            confirmation_token=conf_token,
                            tool_name=action,
                            sanitized_args=sanitized_args,
                            risk_level="high",
                            expires_at_ms=expires_at_ms,
                            human_summary=human_summary,
                            intent_id=active_node.intent_id,
                        ),
                    )
                elif action in {"check_logs", "get_memory_stats", "notify_channel"}:
                    rec = await self.tools.launch_for_intent(
                        active_node.intent_id,
                        action,
                        active_node.entities,
                    )
                    if rec.task is not None:
                        await rec.task

            omni_packet = None
            if self.config.runtime.execution_mode == "omni":
                omni_packet = self.omni_encoder.build_packet(self.session_id, transcript_hint=utterance)

            dag_snapshot = self.dag.snapshot()
            await self.bus.publish(Plane.DATA, "telemetry.intent_dag", dag_snapshot)
            await self._publish_v2_dag_snapshot()
            await self.checkpoint.save_dag(dag_snapshot)

            self.store.add_user_turn(user_turn_id, utterance, timestamp_ms=ts)

            async def _on_ttft_delay() -> None:
                if self.protocol_version == "v2" and self.agent_state != AgentSpeechState.SPEAKING:
                    await self.bot_fsm.transition(
                        "THINKING",
                        f"ttft_cue:{sanitize_for_speech(self.bot_fsm.persona.thinking_cue_text)}",
                        turn_id=user_turn_id,
                    )

            self.timers.start_ttft_watchdog(user_turn_id, _on_ttft_delay)
            behavior_context = self.bot_fsm.build_behavior_context(self.dag, reconcile_results)

            opener_clip: CachedAudioClip | None = None
            if awaiting_confirmation and self.protocol_version == "v2":
                self.timers.cancel_ttft_watchdog()
                opener_clip = self.opener_cache.get("confirm_prefix", self.bot_fsm.persona.voice_id)
                confirm_text = sanitize_for_speech(confirmation_prompts[0])
                coro = self._synthesize_and_stream(
                    reply_text=confirm_text,
                    turn_t0_ns=turn_t0,
                    dag_ms=dag_ms,
                    ttft_ms=0.2,
                    cache_hit=False,
                    is_recovery=False,
                    stream_delay_ms=stream_delay_ms,
                    awaiting_confirmation=True,
                    opener_clip=opener_clip,
                    cancel_event=turn_cancel,
                )
            else:
                if (
                    self.bot_fsm._barge_in_recovery_active
                    and self.protocol_version == "v2"
                ):
                    opener_clip = self.opener_cache.get("pivot_got_it", self.bot_fsm.persona.voice_id)

                if self.llm.use_remote and background_tts and omni_packet is None:
                    cache_hit, cached_tokens, token_iter, ttft_ms = await self.speculative.prepare_token_iterator(
                        store=self.store,
                        dag=self.dag,
                        utterance=utterance,
                        tool_outputs=self.tools.all_results(),
                        cancel_event=turn_cancel,
                        extra_context=behavior_context,
                        omni_packet=omni_packet,
                    )
                    if cache_hit:
                        self.timers.cancel_ttft_watchdog()
                        raw_reply = "".join(cached_tokens or []).strip()
                        reply_text = sanitize_for_speech(raw_reply) or raw_reply
                        coro = self._synthesize_and_stream(
                            reply_text=reply_text,
                            display_text=raw_reply,
                            turn_t0_ns=turn_t0,
                            dag_ms=dag_ms,
                            ttft_ms=ttft_ms,
                            cache_hit=True,
                            is_recovery=False,
                            stream_delay_ms=stream_delay_ms,
                            awaiting_confirmation=False,
                            auto_advance_pending=actionable,
                            opener_clip=opener_clip,
                            cancel_event=turn_cancel,
                        )
                    else:
                        coro = self._synthesize_and_stream(
                            reply_text="",
                            token_stream=token_iter,
                            turn_t0_ns=turn_t0,
                            dag_ms=dag_ms,
                            ttft_ms=0.0,
                            cache_hit=False,
                            is_recovery=False,
                            stream_delay_ms=stream_delay_ms,
                            awaiting_confirmation=False,
                            auto_advance_pending=actionable,
                            opener_clip=opener_clip,
                            cancel_event=turn_cancel,
                        )
                else:
                    try:
                        cache_hit, tokens, ttft_ms = await self.speculative.consume_or_stream(
                            store=self.store,
                            dag=self.dag,
                            utterance=utterance,
                            tool_outputs=self.tools.all_results(),
                            cancel_event=turn_cancel,
                            extra_context=behavior_context,
                            omni_packet=omni_packet,
                        )
                    finally:
                        self.timers.cancel_ttft_watchdog()

                    raw_reply = "".join(tokens).strip()
                    if confirmation_prompts and self.protocol_version == "v2":
                        combined = (
                            f"{raw_reply} {confirmation_prompts[0]}".strip()
                            if raw_reply
                            else confirmation_prompts[0]
                        )
                    else:
                        combined = raw_reply
                    reply_text = sanitize_for_speech(combined) or combined
                    coro = self._synthesize_and_stream(
                        reply_text=reply_text,
                        display_text=combined,
                        turn_t0_ns=turn_t0,
                        dag_ms=dag_ms,
                        ttft_ms=ttft_ms,
                        cache_hit=cache_hit,
                        is_recovery=False,
                        stream_delay_ms=stream_delay_ms,
                        awaiting_confirmation=awaiting_confirmation,
                        auto_advance_pending=actionable,
                        opener_clip=opener_clip,
                        cancel_event=turn_cancel,
                    )
            if background_tts:
                self._active_cancel_event = turn_cancel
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
            await self.bot_fsm.transition(
                "BACKCHANNEL_ACK",
                "backchannel_bypass",
                turn_id=self._active_turn_id or "",
            )
            self._partial_transcript_buf = ""
            self.asr.reset()
            if self.agent_state == AgentSpeechState.SPEAKING:
                await self.bot_fsm.transition(
                    "SPEAKING",
                    "resume_smooth",
                    turn_id=self._active_turn_id or "",
                )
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
                await self._publish_v2_dag_snapshot()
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
                await self._publish_v2_dag_snapshot()
                await self.speculative.start_prefetch(
                    store=self.store,
                    dag=self.dag,
                    utterance=self._pre_pause_partial,
                    tool_outputs=self.tools.all_results(),
                    extra_context=self.bot_fsm.build_behavior_context(self.dag),
                )
            return

        if decision.action_directive == ActionDirective.PROMOTE_SPECULATIVE_STREAM:
            utterance = self._partial_transcript_buf.strip()
            stream_turn_id = self._asr_stream_turn_id
            is_cont = bool(self._pre_pause_partial)
            self._reset_asr_turn_state()
            if utterance:
                self._last_latency = self._last_latency.model_copy(
                    update={
                        "media_ingest_ms": round(media_ingest_ms, 3),
                        "arbitration_ms": round(arb_ms, 3),
                        "streaming_asr_ms": round(asr_ms, 3),
                    }
                )
                self.submit_user_utterance(
                    utterance=utterance,
                    timestamp_ms=decision.timestamp_ms,
                    is_post_pause_continuation=is_cont,
                    stream_delay_ms=20.0,
                    pre_turn_id=stream_turn_id,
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
        is_greeting: bool = False,
        awaiting_confirmation: bool = False,
        auto_advance_pending: bool = True,
        opener_clip: CachedAudioClip | None = None,
        token_stream: AsyncIterator[str] | None = None,
        cancel_event: asyncio.Event | None = None,
        display_text: str = "",
    ) -> DualHorizonState:
        self._turn_seq += 1
        turn_id = f"turn_{self._turn_seq:04d}"
        self._active_turn_id = turn_id
        self._active_epoch = self.ring_buffer.begin_turn(turn_id)
        self.alignment.reset_turn()
        local_cancel = cancel_event if cancel_event is not None else asyncio.Event()
        self._active_cancel_event = local_cancel
        self.agent_state = AgentSpeechState.SPEAKING
        self.store.begin_assistant_turn(turn_id)
        self.last_cached_opener_ttfa_ms = None
        self.last_dynamic_clause1_ttfa_ms = None

        first_tts_ms: float | None = None
        measured_llm_ttft_ms: float = ttft_ms
        frame_ms = self.config.runtime.frame_duration_ms
        pace_start: float | None = None
        pace_step = 0
        raw_stream_collector: list[str] = []

        chunk_queue: asyncio.Queue[tuple[bytes, list[SpeculativeToken], float, bool, bool] | None] = (
            asyncio.Queue(maxsize=3)
        )
        producer_done = asyncio.Event()
        produced_samples = 0
        next_word_idx = 0

        if opener_clip is not None:
            t_open0 = time.perf_counter_ns()
            shifted = opener_clip.retime_alignments(offset_ms=0.0, start_word_idx=0)
            produced_samples += len(opener_clip.pcm_s16le) // self.ring_buffer.bytes_per_sample
            next_word_idx += len(shifted)
            open_ms = (time.perf_counter_ns() - t_open0) / 1_000_000.0
            self.last_cached_opener_ttfa_ms = round(open_ms, 3)
            await chunk_queue.put(
                (opener_clip.pcm_s16le, shifted, open_ms, (not bool(reply_text.strip()) and token_stream is None), True)
            )

        async def _synthesize_clause(clause_text: str, is_first_clause: bool) -> bool:
            nonlocal produced_samples, next_word_idx
            if local_cancel.is_set() or not clause_text.strip():
                return False
            clause_offset_ms = (produced_samples * 1000.0) / self.tts.sample_rate_hz
            pcm_bytes, alignments, _, clause_wall_ms = await self.tts.synthesize_single_clause(
                clause_text,
                voice=self.tts.voice,
                start_word_idx=next_word_idx,
                start_offset_ms=clause_offset_ms,
            )
            if local_cancel.is_set() or not pcm_bytes:
                return False
            if is_first_clause:
                self.tts.last_ttfa_ms = round(clause_wall_ms, 2)
                self.last_dynamic_clause1_ttfa_ms = round(clause_wall_ms, 2)
            produced_samples += len(pcm_bytes) // self.ring_buffer.bytes_per_sample
            next_word_idx += len(alignments)
            await chunk_queue.put(
                (pcm_bytes, alignments, clause_wall_ms, False, False)
            )
            return True

        async def _produce_dynamic() -> None:
            nonlocal measured_llm_ttft_ms
            try:
                if token_stream is not None:
                    def _mark_first_tok() -> None:
                        nonlocal measured_llm_ttft_ms
                        measured_llm_ttft_ms = round((time.perf_counter_ns() - turn_t0_ns) / 1_000_000.0, 3)
                        self.timers.cancel_ttft_watchdog()

                    clause_idx = 0
                    async for clause in _iter_streaming_clauses(
                        token_stream,
                        first_clause_max_words=self.tts.first_clause_max_words,
                        clause_max_words=self.tts.clause_max_words,
                        cancel_event=local_cancel,
                        on_first_token=_mark_first_tok,
                        raw_collector=raw_stream_collector,
                    ):
                        if local_cancel.is_set():
                            break
                        if await _synthesize_clause(clause, clause_idx == 0):
                            clause_idx += 1
                else:
                    cleaned = reply_text.strip()
                    if cleaned and not local_cancel.is_set():
                        clauses = split_streaming_clauses(
                            cleaned,
                            first_clause_max_words=self.tts.first_clause_max_words,
                            clause_max_words=self.tts.clause_max_words,
                        )
                        for idx, clause in enumerate(clauses):
                            if local_cancel.is_set():
                                break
                            await _synthesize_clause(clause, idx == 0)
                if not local_cancel.is_set():
                    await chunk_queue.put(None)
            except asyncio.CancelledError:
                raise
            finally:
                self.timers.cancel_ttft_watchdog()
                producer_done.set()
                if local_cancel.is_set() and not chunk_queue.full():
                    try:
                        chunk_queue.put_nowait(None)
                    except asyncio.QueueFull:
                        pass

        self._active_producer_task = asyncio.create_task(_produce_dynamic(), name=f"tts-producer-{turn_id}")

        async def _drain_step(expect_more: bool = False) -> None:
            nonlocal pace_step, pace_start
            frame = self.ring_buffer.read_frame(frame_ms, expect_more=expect_more)
            if not frame:
                if expect_more and stream_delay_ms > 0:
                    await asyncio.sleep(stream_delay_ms / 1000.0)
                return
            is_last = self.ring_buffer.available_bytes == 0 and not expect_more
            await self.webrtc.send_outbound_pcm(
                frame,
                turn_id=turn_id,
                epoch=self._active_epoch,
                is_final=is_last,
            )
            await self.alignment.update_played_ms(self.ring_buffer.played_audio_ms)
            if stream_delay_ms > 0:
                if pace_start is None:
                    pace_start = time.perf_counter()
                pace_step += 1
                target_t = pace_start + (pace_step * stream_delay_ms) / 1000.0
                remaining = target_t - time.perf_counter()
                if remaining > 0:
                    await asyncio.sleep(remaining)

        async def _ingest_chunk(
            pcm_bytes: bytes,
            alignments: list[SpeculativeToken],
            chunk_ttfb_ms: float,
            is_final_chunk: bool,
            is_cached_clip: bool,
        ) -> None:
            nonlocal first_tts_ms
            if self._active_cancel_event.is_set():
                return
            pcm_arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            chunk_rms = float(np.sqrt(np.mean(pcm_arr**2))) if pcm_arr.size else 0.0
            self._last_bot_output_rms = chunk_rms
            if first_tts_ms is None:
                first_tts_ms = chunk_ttfb_ms
                target_state: BotLifecycleState = "GREETING" if is_greeting else "SPEAKING"
                await self.bot_fsm.transition(
                    target_state,
                    "cached_opener_streaming" if is_cached_clip else "tts_streaming",
                    turn_id=turn_id,
                    audio_rms=round(min(1.0, chunk_rms * 2.5), 4),
                )
            self.store.append_speculative_tokens(alignments)

            if self.protocol_version == "v2":
                await self.bus.publish_immediate(
                    Plane.DATA,
                    "v2.audio.tts_chunk",
                    AudioTtsChunkEvent(
                        turn_id=turn_id,
                        epoch=self._active_epoch,
                        sample_rate_hz=self.tts.sample_rate_hz,
                        pcm_b64=base64.b64encode(pcm_bytes).decode("ascii"),
                        is_final=is_final_chunk,
                    ),
                )
                streamed_words = _tokens_to_streamed_words(self.store.snapshot().speculative_tokens)
                if streamed_words:
                    await self.bus.publish_immediate(
                        Plane.DATA,
                        "v2.transcript.word_stream",
                        TranscriptWordStreamEvent(
                            turn_id=turn_id,
                            speaker="bot",
                            words=streamed_words,
                            is_final=False,
                        ),
                    )

            while (
                not self._active_cancel_event.is_set()
                and len(pcm_bytes) > self.ring_buffer.free_bytes
                and self.ring_buffer.available_bytes > 0
            ):
                await _drain_step(expect_more=True)

            if not self._active_cancel_event.is_set():
                self.ring_buffer.write_pcm(pcm_bytes, epoch=self._active_epoch)

        stream_eof = False
        while not self._active_cancel_event.is_set():
            while not chunk_queue.empty():
                item = chunk_queue.get_nowait()
                if item is None:
                    stream_eof = True
                else:
                    await _ingest_chunk(*item)

            if not stream_eof and producer_done.is_set() and chunk_queue.empty():
                stream_eof = True

            if self.ring_buffer.available_bytes > 0:
                await _drain_step(expect_more=not stream_eof)
            elif stream_eof:
                break
            else:
                item = await chunk_queue.get()
                if item is None:
                    stream_eof = True
                else:
                    await _ingest_chunk(*item)

        if self._active_producer_task is not None:
            if not self._active_producer_task.done() and self._active_cancel_event.is_set():
                self._active_producer_task.cancel()
            try:
                await self._active_producer_task
            except asyncio.CancelledError:
                pass
            self._active_producer_task = None

        self._bot_playback_ended_at_mono = time.monotonic()
        if self._active_cancel_event.is_set():
            return self.store.snapshot()

        state = self.store.finalize_turn()
        if is_recovery:
            state = state.model_copy(update={"generation_state": GenerationState.RECOVERED})
        self.agent_state = AgentSpeechState.LISTENING
        if not is_greeting:
            self.bot_fsm.clear_barge_in_recovery()

        raw_screen_text = (display_text or "".join(raw_stream_collector)).strip()
        has_rich_markup = bool(raw_screen_text and ("```" in raw_screen_text or "http://" in raw_screen_text or "https://" in raw_screen_text))
        if has_rich_markup and not is_recovery:
            self.store.replace_last_assistant_display(turn_id, raw_screen_text)
            state = self.store.snapshot()

        if self.protocol_version == "v2":
            final_words = (
                _raw_reply_to_display_words(raw_screen_text)
                if has_rich_markup and not is_recovery
                else _tokens_to_streamed_words(state.speculative_tokens, force_spoken=True)
            )
            if final_words:
                await self.bus.publish_immediate(
                    Plane.DATA,
                    "v2.transcript.word_stream",
                    TranscriptWordStreamEvent(
                        turn_id=turn_id,
                        speaker="bot",
                        words=final_words,
                        is_final=True,
                    ),
                )

        # Mark primary active intent resolved and promote only explicit queued secondary tasks
        promoted_next: IntentNode | None = None
        for active in self.dag.active_intents():
            if active.intent_id in self._pending_confirmations:
                continue
            cand = self.dag.resolve_intent(active.intent_id)
            if (
                cand is not None
                and promoted_next is None
                and len(cand.utterance_span.split()) >= 2
                and (bool(cand.depends_on) or bool(cand.entities))
            ):
                promoted_next = cand
        await self.bus.publish(Plane.DATA, "telemetry.intent_dag", self.dag.snapshot())
        await self._publish_v2_dag_snapshot()
        await self.bus.publish(Plane.FEEDBACK, "telemetry.dual_horizon", state)

        total_ms = (time.perf_counter_ns() - turn_t0_ns) / 1_000_000.0
        tts_ttfb = first_tts_ms if first_tts_ms is not None else 0.0
        turnaround_est = min(
            total_ms,
            self._last_latency.media_ingest_ms
            + self._last_latency.arbitration_ms
            + self._last_latency.streaming_asr_ms
            + dag_ms
            + measured_llm_ttft_ms
            + tts_ttfb,
        )
        self._last_latency = self._last_latency.model_copy(
            update={
                "turn_id": turn_id,
                "intent_dag_ms": round(dag_ms, 3),
                "llm_ttft_ms": round(measured_llm_ttft_ms, 3),
                "tts_ttfb_ms": round(tts_ttfb, 3),
                "total_turnaround_ms": round(turnaround_est, 3),
                "speculative_cache_hit": cache_hit,
                "timestamp_ms": int(time.time() * 1000),
            }
        )
        await self.bus.publish(Plane.FEEDBACK, "telemetry.latency", self._last_latency)
        await self._maybe_emit_metrics_tick(force=True)
        await self.checkpoint.append_latency_sample(self.session_id, self._last_latency)

        if (
            self.protocol_version == "v2"
            and auto_advance_pending
            and not awaiting_confirmation
            and not is_greeting
            and promoted_next is not None
        ):
            segue = self.bot_fsm.next_pending_transition_line(promoted_next)
            p_action = promoted_next.entities.get("action")
            if p_action in {"check_logs", "get_memory_stats", "notify_channel"}:
                rec = await self.tools.launch_for_intent(
                    promoted_next.intent_id,
                    p_action,
                    promoted_next.entities,
                )
                if rec.task is not None:
                    await rec.task
            if segue and not self._active_cancel_event.is_set():
                await self._synthesize_and_stream(
                    reply_text=sanitize_for_speech(segue),
                    turn_t0_ns=time.perf_counter_ns(),
                    dag_ms=0.0,
                    ttft_ms=0.1,
                    cache_hit=False,
                    is_recovery=False,
                    stream_delay_ms=stream_delay_ms,
                    auto_advance_pending=False,
                )
                return self.store.snapshot()

        if awaiting_confirmation or self._pending_confirmations:
            await self.bot_fsm.transition("AWAITING_CONFIRMATION", "confirmation_pending", turn_id=turn_id)
        else:
            await self.bot_fsm.transition("LISTENING", "turn_complete", turn_id=turn_id)
            self._arm_silence_watchdog_if_active()
        return state


_SESSIONS: dict[str, CallingAgentSession] = {}
_SHARED_CHECKPOINT: RedisCheckpointStore | None = None
_SHARED_OPENER_CACHE: OpenerAudioCache | None = None
_WARMUP_TTS: KokoroEngine | None = None
_SHARED_ASR_MODEL: Any | None = None

ACTIVE_SESSIONS_GAUGE = Gauge("fda_active_sessions", "Active full-duplex calling sessions")
TURNAROUND_HIST = Histogram("fda_turnaround_ms", "End-to-end conversational turnaround ms")
FLUSH_HIST = Histogram("fda_barge_in_flush_ms", "Audio ring-buffer flush duration ms")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _SHARED_CHECKPOINT, _SHARED_OPENER_CACHE, _WARMUP_TTS, _SHARED_ASR_MODEL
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

    if cfg.runtime.enable_live_asr_load and _SHARED_ASR_MODEL is None:
        warmup_asr = await asyncio.to_thread(
            WhisperStreamingASR,
            sample_rate_hz=cfg.runtime.sample_rate_hz,
            load_model=True,
            cpu_threads=min(4, max(1, int(os.getenv("INFERENCE_NUM_THREADS", "2") or "2"))),
        )
        _SHARED_ASR_MODEL = warmup_asr._model

    llm_warmup_task: asyncio.Task[None] | None = None
    if cfg.reasoning.use_remote_llm and os.getenv("ENV", "development").lower() == "development":
        async def _warm_remote_llm() -> None:
            try:
                import httpx

                base_url = (os.getenv("VLLM_BASE_URL") or cfg.reasoning.primary_url).rstrip("/")
                async with httpx.AsyncClient(timeout=20.0) as client:
                    await client.post(
                        f"{base_url}/chat/completions",
                        json={
                            "model": cfg.reasoning.primary_model,
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 1,
                            "stream": False,
                        },
                    )
                logger.info("remote_llm_warmed", model=cfg.reasoning.primary_model)
            except Exception as exc:
                logger.debug("remote_llm_warmup_skipped", error=str(exc))

        llm_warmup_task = asyncio.create_task(_warm_remote_llm(), name="remote-llm-warmup")

    if cfg.runtime.enable_video_arbitration:
        def _warm_visual_imports() -> None:
            vc = VisualCuesExtractor(fps=float(cfg.runtime.video_sample_fps))
            vc.close()

        await asyncio.to_thread(_warm_visual_imports)

    _SHARED_OPENER_CACHE = OpenerAudioCache()
    _warmup_registry = load_persona_registry()
    _warmup_persona = _warmup_registry.get(cfg.runtime.default_persona_id)
    _WARMUP_TTS = await asyncio.to_thread(
        KokoroEngine,
        voice=_warmup_persona.voice_id,
        sample_rate_hz=cfg.runtime.outbound_sample_rate_hz,
        first_clause_max_words=cfg.runtime.tts_first_clause_max_words,
        clause_max_words=cfg.runtime.tts_clause_max_words,
        load_pipeline=cfg.runtime.enable_live_tts_load,
        accelerator=cfg.runtime.tts_accelerator,
        ov_device=cfg.runtime.tts_ov_device,
    )
    _SHARED_OPENER_CACHE.start_background_warmup(_WARMUP_TTS, _warmup_registry)

    yield
    if llm_warmup_task is not None and not llm_warmup_task.done():
        llm_warmup_task.cancel()
        try:
            await llm_warmup_task
        except asyncio.CancelledError:
            pass
    for sess in list(_SESSIONS.values()):
        await sess.close()
    _SESSIONS.clear()
    if _SHARED_OPENER_CACHE is not None:
        await _SHARED_OPENER_CACHE.cancel_warmup()
        _SHARED_OPENER_CACHE = None
    if _WARMUP_TTS is not None:
        _WARMUP_TTS.close()
        _WARMUP_TTS = None
    _SHARED_ASR_MODEL = None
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
        "opener_cache_clips": _SHARED_OPENER_CACHE.size if _SHARED_OPENER_CACHE else 0,
        "default_greeting_cached": bool(
            _SHARED_OPENER_CACHE is not None and _SHARED_OPENER_CACHE.get("greeting_aria_ops", "af_heart") is not None
        ),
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

    protocol = websocket.query_params.get("protocol", "v1").lower()
    if protocol not in ("v1", "v2"):
        protocol = "v1"

    await websocket.accept()
    session = await asyncio.to_thread(
        CallingAgentSession,
        session_id=session_id or str(uuid.uuid4()),
        config=cfg,
        checkpoint_store=_SHARED_CHECKPOINT,
        protocol_version=protocol,
        opener_cache=_SHARED_OPENER_CACHE,
        shared_tts=_WARMUP_TTS,
        shared_asr_model=_SHARED_ASR_MODEL,
    )
    _SESSIONS[session.session_id] = session
    ACTIVE_SESSIONS_GAUGE.set(len(_SESSIONS))

    async def _send_text(msg: str) -> None:
        await websocket.send_text(msg)

    session.datachannel.register_sink("ws_client", _send_text)
    await session.start()

    try:
        if protocol == "v2":
            await session.bot_fsm.transition("CONNECTING", "ws_connected")
            await session._publish_v2_dag_snapshot()
            await session._maybe_emit_metrics_tick(force=True)
            await session.bot_fsm.transition("LISTENING", "ready")

            while True:
                raw = await websocket.receive_text()
                try:
                    payload = json.loads(raw)
                    cmd = parse_client_envelope(payload)
                    ctype = cmd.type

                    if ctype == "audio.pcm_chunk":
                        if not session._muted:
                            pcm = base64.b64decode(cmd.pcm_b64)
                            await session.ingest_audio_frame(
                                pcm,
                                transcript_hint=cmd.transcript_hint,
                                timestamp_ms=cmd.timestamp_ms,
                            )
                    elif ctype == "video.keyframe":
                        jpeg_bytes = base64.b64decode(cmd.jpeg_b64)
                        rgb = await asyncio.to_thread(_decode_jpeg_to_rgb, jpeg_bytes)
                        await session.ingest_video_frame(
                            rgb,
                            timestamp_ms=cmd.frame_timestamp_ms,
                            speech_active=(session.agent_state == AgentSpeechState.SPEAKING),
                        )
                        await session._maybe_emit_metrics_tick()
                    elif ctype == "audio.playback_ack":
                        if (
                            cmd.turn_id
                            and cmd.turn_id == (session._active_turn_id or "")
                            and session.agent_state == AgentSpeechState.SPEAKING
                        ):
                            await session.alignment.on_client_playback_ack(cmd.played_audio_ms)
                    elif ctype == "control.confirm_tool_execution":
                        session.submit_tool_confirmation(
                            confirmation_token=cmd.confirmation_token,
                            approved=cmd.approved,
                            stream_delay_ms=20.0,
                        )
                    elif ctype == "control.bot_config_update":
                        await session.apply_bot_config_v2(
                            persona_id=cmd.persona_id,
                            voice_id=cmd.voice_id,
                            verbosity=cmd.verbosity,
                            interruption_sensitivity=cmd.interruption_sensitivity,
                        )
                    elif ctype == "control.call_lifecycle":
                        if cmd.action == "start_call":
                            await session.start_call_v2(background_tts=True)
                        elif cmd.action == "end_call":
                            await session.end_call_v2()
                        elif cmd.action == "mute":
                            session._muted = True
                            session._partial_transcript_buf = ""
                        elif cmd.action == "unmute":
                            session._muted = False
                        elif cmd.action == "manual_barge_in":
                            receipt, _ = await session.handle_hard_barge_in()
                            FLUSH_HIST.observe(receipt.flush_duration_ms)
                    elif ctype == "control.user_utterance":
                        session.submit_user_utterance(
                            utterance=cmd.text,
                            is_post_pause_continuation=cmd.is_post_pause,
                            stream_delay_ms=20.0,
                        )
                except (json.JSONDecodeError, ValidationError, ValueError, KeyError, binascii.Error) as exc:
                    err = ControlErrorEvent(code="INVALID_PAYLOAD", detail=str(exc))
                    await websocket.send_text(err.model_dump_json())
        else:
            # Hydrate connected legacy UI immediately with empty DAG and DualHorizon baseline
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
                        jpeg_bytes = base64.b64decode(msg["jpeg_b64"])
                        rgb = await asyncio.to_thread(_decode_jpeg_to_rgb, jpeg_bytes)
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
    except (WebSocketDisconnect, RuntimeError):
        logger.info("ws_client_disconnected", session_id=session.session_id)
    finally:
        session.datachannel.unregister_sink("ws_client")
        if _SESSIONS.get(session.session_id) is session:
            _SESSIONS.pop(session.session_id, None)
        ACTIVE_SESSIONS_GAUGE.set(len(_SESSIONS))
        await session.close()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("services.agent_core.main:app", host="0.0.0.0", port=8080, reload=False)
