"""Strict Pydantic v2 schemas for EventBus, WebRTC DataChannel, Memory, and Intent DAG."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class AgentSpeechState(str, Enum):
    LISTENING = "LISTENING"
    SPEAKING = "SPEAKING"


class TurnClassification(str, Enum):
    BACKCHANNEL = "BACKCHANNEL"
    THINKING_PAUSE = "THINKING_PAUSE"
    SOFT_CORRECTION = "SOFT_CORRECTION"
    HARD_BARGE_IN = "HARD_BARGE_IN"
    END_OF_TURN = "END_OF_TURN"


class ActionDirective(str, Enum):
    CONTINUE_AGENT_PLAYBACK = "CONTINUE_AGENT_PLAYBACK"
    TRIGGER_SPECULATIVE_PREFETCH = "TRIGGER_SPECULATIVE_PREFETCH"
    RECONCILE_SOFT_CORRECTION = "RECONCILE_SOFT_CORRECTION"
    FLUSH_AUDIO_AND_ROLLBACK = "FLUSH_AUDIO_AND_ROLLBACK"
    PROMOTE_SPECULATIVE_STREAM = "PROMOTE_SPECULATIVE_STREAM"


class PitchContour(str, Enum):
    FLAT_AFFIRMATIVE = "FLAT_AFFIRMATIVE"
    FALLING_TERMINAL = "FALLING_TERMINAL"
    RISING_INTERROGATIVE = "RISING_INTERROGATIVE"
    SILENT = "SILENT"


class ArbitrationSignals(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vad_prob: float = Field(..., ge=0.0, le=1.0)
    speech_duration_ms: float = Field(..., ge=0.0)
    pitch_contour: PitchContour = PitchContour.FLAT_AFFIRMATIVE
    eou_semantic_prob: float = Field(..., ge=0.0, le=1.0)
    lip_aperture_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    gaze_averted: bool = False
    head_nod_detected: bool = False
    rel_energy: float = Field(default=0.0, ge=0.0)
    interrupt_score: float = Field(default=0.0)
    eot_score: float = Field(default=0.0)


class TurnArbitrationDecision(BaseModel):
    """Section 4.1 Turn Arbitration Decision contract."""

    model_config = ConfigDict(extra="forbid")

    event_type: Literal["TURN_ARBITRATION_DECISION"] = "TURN_ARBITRATION_DECISION"
    timestamp_ms: int = Field(..., ge=0)
    classification: TurnClassification
    confidence: float = Field(..., ge=0.0, le=1.0)
    signals: ArbitrationSignals
    action_directive: ActionDirective


class GenerationState(str, Enum):
    IDLE = "IDLE"
    PREFETCHING = "PREFETCHING"
    STREAMING = "STREAMING"
    COMPLETED = "COMPLETED"
    INTERRUPTED = "INTERRUPTED"
    RECOVERED = "RECOVERED"


class SpeculativeToken(BaseModel):
    """Word-aligned token stored in Dual-Horizon Speculative Buffer."""

    model_config = ConfigDict(extra="forbid")

    idx: int = Field(..., ge=0)
    word: str = Field(..., min_length=1)
    start_ms: float = Field(..., ge=0.0)
    end_ms: float = Field(..., ge=0.0)
    committed: bool = False


class DualHorizonState(BaseModel):
    """Section 4.2 Word-Aligned TTS Telemetry & Dual-Horizon State contract."""

    model_config = ConfigDict(extra="forbid")

    event_type: Literal["DUAL_HORIZON_STATE"] = "DUAL_HORIZON_STATE"
    turn_id: str = Field(..., min_length=1)
    generation_state: GenerationState
    played_audio_ms: float = Field(..., ge=0.0)
    speculative_tokens: list[SpeculativeToken] = Field(default_factory=list)
    committed_transcript_after_rollback: str = ""
    rolled_back_words: list[str] = Field(default_factory=list)
    recovery_available: bool = False


class IntentStatus(str, Enum):
    PENDING = "PENDING"
    ACTIVE = "ACTIVE"
    SUPERSEDED = "SUPERSEDED"
    RESOLVED = "RESOLVED"


class IntentNode(BaseModel):
    """Single node inside the Episodic Intent DAG."""

    model_config = ConfigDict(extra="forbid")

    intent_id: str = Field(..., min_length=1)
    utterance_span: str = Field(..., min_length=1)
    status: IntentStatus = IntentStatus.PENDING
    priority: int = Field(default=1, ge=1)
    superseded_by: str | None = None
    depends_on: list[str] = Field(default_factory=list)
    entities: dict[str, Any] = Field(default_factory=dict)
    timestamp_ms: int = Field(..., ge=0)


class EpisodicIntentDAG(BaseModel):
    """Section 4.3 Episodic Intent DAG wire contract."""

    model_config = ConfigDict(extra="forbid")

    event_type: Literal["INTENT_DAG_UPDATE"] = "INTENT_DAG_UPDATE"
    session_id: str = Field(..., min_length=1)
    dag_version: int = Field(..., ge=0)
    nodes: list[IntentNode] = Field(default_factory=list)


class ReconciliationOp(str, Enum):
    NEW_INTENT = "NEW_INTENT"
    MERGE = "MERGE"
    SUPERSEDE = "SUPERSEDE"
    APPEND_QUEUE = "APPEND_QUEUE"


class ReconciliationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: ReconciliationOp
    target_intent_id: str | None = None
    utterance_span: str
    entities: dict[str, Any] = Field(default_factory=dict)
    cancelled_intent_ids: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class LatencyTelemetry(BaseModel):
    """Section 6.2 Stage-by-stage millisecond latency metrics."""

    model_config = ConfigDict(extra="forbid")

    event_type: Literal["LATENCY_TELEMETRY"] = "LATENCY_TELEMETRY"
    turn_id: str = ""
    media_ingest_ms: float = Field(default=0.0, ge=0.0)
    arbitration_ms: float = Field(default=0.0, ge=0.0)
    streaming_asr_ms: float = Field(default=0.0, ge=0.0)
    intent_dag_ms: float = Field(default=0.0, ge=0.0)
    llm_ttft_ms: float = Field(default=0.0, ge=0.0)
    tts_ttfb_ms: float = Field(default=0.0, ge=0.0)
    total_turnaround_ms: float = Field(default=0.0, ge=0.0)
    barge_in_flush_ms: float = Field(default=0.0, ge=0.0)
    speculative_cache_hit: bool = False
    timestamp_ms: int = Field(default=0, ge=0)


class MediaAudioFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    pcm_s16le: bytes
    sample_rate_hz: int = 16000
    timestamp_ms: int


class MediaVideoFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    rgb_bytes: bytes
    jpeg_bytes: bytes | None = None
    timestamp_ms: int
    fps_mode: Literal["idle_1fps", "active_2fps"] = "active_2fps"


class OutboundAudioChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_id: str
    epoch: int
    pcm_s16le: bytes
    sample_rate_hz: int = 24000
    word_alignments: list[SpeculativeToken] = Field(default_factory=list)
    is_final: bool = False
