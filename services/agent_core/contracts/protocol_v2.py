"""Frozen Track 0 Protocol v2 contracts mirroring contracts/duplex_protocol_v2.json."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

BotLifecycleState = Literal[
    "IDLE",
    "CONNECTING",
    "GREETING",
    "LISTENING",
    "THINKING",
    "SPEAKING",
    "BACKCHANNEL_ACK",
    "RECOVERING_BARGE_IN",
    "AWAITING_CONFIRMATION",
    "WRAPPING_UP",
]

SpeakerRole = Literal["user", "bot"]
WordStreamStatus = Literal["speculative", "spoken", "rolled_back"]
ProtocolIntentStatus = Literal["ACTIVE", "PENDING", "SUPERSEDED", "RESOLVED"]
RiskLevel = Literal["low", "medium", "high", "critical"]
IceConnectionState = Literal["new", "checking", "connected", "reconnecting", "disconnected", "local_ws"]
BotVerbosity = Literal["concise", "balanced", "detailed"]
InterruptionSensitivity = Literal["low", "medium", "high"]
CallLifecycleAction = Literal["start_call", "end_call", "mute", "unmute", "manual_barge_in"]


class StreamedWord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    word: str = Field(..., min_length=1)
    start_ms: float = Field(..., ge=0.0)
    end_ms: float = Field(..., ge=0.0)
    status: WordStreamStatus


class ProtocolIntentNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent_id: str = Field(..., min_length=1)
    utterance_span: str = Field(..., min_length=1)
    status: ProtocolIntentStatus
    entities: dict[str, Any] = Field(default_factory=dict)
    updated_at_ms: int = Field(..., ge=0)
    superseded_by: str | None = None
    depends_on: list[str] = Field(default_factory=list)


# ---- Server -> Client Envelopes ----


class BotStateChangedEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_type: Literal["bot.state_changed"] = "bot.state_changed"
    state: BotLifecycleState
    reason: str = Field(..., min_length=1)
    turn_id: str = ""
    timestamp_ms: int = Field(..., ge=0)
    audio_rms: float = Field(default=0.0, ge=0.0, le=1.0)


class TranscriptWordStreamEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_type: Literal["transcript.word_stream"] = "transcript.word_stream"
    turn_id: str = Field(..., min_length=1)
    speaker: SpeakerRole
    words: list[StreamedWord]
    is_final: bool = False


class TranscriptRollbackAppliedEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_type: Literal["transcript.rollback_applied"] = "transcript.rollback_applied"
    turn_id: str = Field(..., min_length=1)
    interrupted_at_ms: float = Field(..., ge=0.0)
    committed_text: str
    dropped_unspoken_text: str
    flush_ms: float = Field(..., ge=0.0)


class IntentDagSnapshotEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_type: Literal["intent.dag_snapshot"] = "intent.dag_snapshot"
    nodes: list[ProtocolIntentNode] = Field(default_factory=list)
    active_intent_id: str | None = None
    queued_count: int = Field(..., ge=0)


class ControlConfirmationRequiredEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_type: Literal["control.confirmation_required"] = "control.confirmation_required"
    confirmation_token: str = Field(..., min_length=1)
    tool_name: str = Field(..., min_length=1)
    sanitized_args: dict[str, Any] = Field(default_factory=dict)
    risk_level: RiskLevel
    expires_at_ms: int = Field(..., ge=0)
    human_summary: str = Field(..., min_length=1)
    intent_id: str | None = None


class ControlBargeInFlushEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_type: Literal["control.barge_in_flush"] = "control.barge_in_flush"
    turn_id: str = Field(..., min_length=1)
    epoch: int = Field(..., ge=0)
    reason: str = Field(..., min_length=1)
    flush_ms: float = Field(..., ge=0.0)


class TelemetryMetricsTickEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_type: Literal["telemetry.metrics_tick"] = "telemetry.metrics_tick"
    vad_prob: float = Field(..., ge=0.0, le=1.0)
    eou_score: float = Field(..., ge=0.0, le=1.0)
    interrupt_score: float = Field(..., ge=0.0, le=1.5)
    lip_aperture: float = Field(..., ge=0.0, le=1.0)
    gaze_aversion: float = Field(..., ge=0.0, le=1.0)
    ring_buffer_fill_ms: float = Field(..., ge=0.0)
    ttfa_ms: float = Field(..., ge=0.0)
    rtf: float = Field(..., ge=0.0)
    ice_state: IceConnectionState
    ws_rtt_ms: float = Field(..., ge=0.0)


class AudioTtsChunkEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_type: Literal["audio.tts_chunk"] = "audio.tts_chunk"
    turn_id: str = Field(..., min_length=1)
    epoch: int = Field(..., ge=0)
    sample_rate_hz: int = Field(default=24000, ge=8000, le=48000)
    pcm_b64: str = Field(..., min_length=1)
    is_final: bool = False


class ControlErrorEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_type: Literal["control.error"] = "control.error"
    code: str = Field(..., min_length=1)
    detail: str


ServerEnvelope = Annotated[
    Union[
        BotStateChangedEvent,
        TranscriptWordStreamEvent,
        TranscriptRollbackAppliedEvent,
        IntentDagSnapshotEvent,
        ControlConfirmationRequiredEvent,
        ControlBargeInFlushEvent,
        TelemetryMetricsTickEvent,
        AudioTtsChunkEvent,
        ControlErrorEvent,
    ],
    Field(discriminator="event_type"),
]

SERVER_ENVELOPE_ADAPTER: TypeAdapter[ServerEnvelope] = TypeAdapter(ServerEnvelope)


# ---- Client -> Server Envelopes ----


class AudioPcmChunkCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["audio.pcm_chunk"] = "audio.pcm_chunk"
    pcm_b64: str = Field(..., min_length=1)
    seq: int = Field(..., ge=0)
    timestamp_ms: int = Field(..., ge=0)
    transcript_hint: str | None = None


class VideoKeyframeCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["video.keyframe"] = "video.keyframe"
    jpeg_b64: str = Field(..., min_length=1)
    frame_timestamp_ms: int = Field(..., ge=0)
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)


class AudioPlaybackAckCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["audio.playback_ack"] = "audio.playback_ack"
    turn_id: str = Field(..., min_length=1)
    played_audio_ms: float = Field(..., ge=0.0)
    client_jitter_ms: float = Field(default=0.0, ge=0.0)


class ConfirmToolExecutionCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["control.confirm_tool_execution"] = "control.confirm_tool_execution"
    confirmation_token: str = Field(..., min_length=1)
    approved: bool


class BotConfigUpdateCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["control.bot_config_update"] = "control.bot_config_update"
    persona_id: str = Field(..., min_length=1)
    voice_id: str = Field(..., min_length=1)
    verbosity: BotVerbosity
    interruption_sensitivity: InterruptionSensitivity


class CallLifecycleCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["control.call_lifecycle"] = "control.call_lifecycle"
    action: CallLifecycleAction


class UserUtteranceCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["control.user_utterance"] = "control.user_utterance"
    text: str = Field(..., min_length=1)
    is_post_pause: bool = False


ClientEnvelope = Annotated[
    Union[
        AudioPcmChunkCommand,
        VideoKeyframeCommand,
        AudioPlaybackAckCommand,
        ConfirmToolExecutionCommand,
        BotConfigUpdateCommand,
        CallLifecycleCommand,
        UserUtteranceCommand,
    ],
    Field(discriminator="type"),
]

CLIENT_ENVELOPE_ADAPTER: TypeAdapter[ClientEnvelope] = TypeAdapter(ClientEnvelope)


def parse_server_envelope(payload: dict[str, Any] | str) -> ServerEnvelope:
    if isinstance(payload, str):
        return SERVER_ENVELOPE_ADAPTER.validate_json(payload)
    return SERVER_ENVELOPE_ADAPTER.validate_python(payload)


def parse_client_envelope(payload: dict[str, Any] | str) -> ClientEnvelope:
    if isinstance(payload, str):
        return CLIENT_ENVELOPE_ADAPTER.validate_json(payload)
    return CLIENT_ENVELOPE_ADAPTER.validate_python(payload)
