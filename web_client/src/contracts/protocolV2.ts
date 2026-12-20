import { z } from 'zod';

export const BotLifecycleStateSchema = z.enum([
  'IDLE',
  'CONNECTING',
  'GREETING',
  'LISTENING',
  'THINKING',
  'SPEAKING',
  'BACKCHANNEL_ACK',
  'RECOVERING_BARGE_IN',
  'AWAITING_CONFIRMATION',
  'WRAPPING_UP',
]);
export type BotLifecycleState = z.infer<typeof BotLifecycleStateSchema>;

export const SpeakerRoleSchema = z.enum(['user', 'bot']);
export type SpeakerRole = z.infer<typeof SpeakerRoleSchema>;

export const WordStreamStatusSchema = z.enum(['speculative', 'spoken', 'rolled_back']);
export type WordStreamStatus = z.infer<typeof WordStreamStatusSchema>;

export const ProtocolIntentStatusSchema = z.enum(['ACTIVE', 'PENDING', 'SUPERSEDED', 'RESOLVED']);
export type ProtocolIntentStatus = z.infer<typeof ProtocolIntentStatusSchema>;

export const RiskLevelSchema = z.enum(['low', 'medium', 'high', 'critical']);
export type RiskLevel = z.infer<typeof RiskLevelSchema>;

export const IceConnectionStateSchema = z.enum([
  'new',
  'checking',
  'connected',
  'reconnecting',
  'disconnected',
  'local_ws',
]);
export type IceConnectionState = z.infer<typeof IceConnectionStateSchema>;

export const BotVerbositySchema = z.enum(['concise', 'balanced', 'detailed']);
export type BotVerbosity = z.infer<typeof BotVerbositySchema>;

export const InterruptionSensitivitySchema = z.enum(['low', 'medium', 'high']);
export type InterruptionSensitivity = z.infer<typeof InterruptionSensitivitySchema>;

export const CallLifecycleActionSchema = z.enum([
  'start_call',
  'end_call',
  'mute',
  'unmute',
  'manual_barge_in',
]);
export type CallLifecycleAction = z.infer<typeof CallLifecycleActionSchema>;

export const StreamedWordSchema = z
  .object({
    word: z.string().min(1),
    start_ms: z.number().min(0),
    end_ms: z.number().min(0),
    status: WordStreamStatusSchema,
  })
  .strict();
export type StreamedWord = z.infer<typeof StreamedWordSchema>;

export const ProtocolIntentNodeSchema = z
  .object({
    intent_id: z.string().min(1),
    utterance_span: z.string().min(1),
    status: ProtocolIntentStatusSchema,
    entities: z.record(z.string(), z.unknown()),
    updated_at_ms: z.number().int().min(0),
    superseded_by: z.string().nullable().optional(),
    depends_on: z.array(z.string()).optional(),
  })
  .strict();
export type ProtocolIntentNode = z.infer<typeof ProtocolIntentNodeSchema>;

// ---- Server -> Client Envelopes ----

export const BotStateChangedEventSchema = z
  .object({
    event_type: z.literal('bot.state_changed'),
    state: BotLifecycleStateSchema,
    reason: z.string().min(1),
    turn_id: z.string(),
    timestamp_ms: z.number().int().min(0),
    audio_rms: z.number().min(0).max(1),
  })
  .strict();
export type BotStateChangedEvent = z.infer<typeof BotStateChangedEventSchema>;

export const TranscriptWordStreamEventSchema = z
  .object({
    event_type: z.literal('transcript.word_stream'),
    turn_id: z.string().min(1),
    speaker: SpeakerRoleSchema,
    words: z.array(StreamedWordSchema),
    is_final: z.boolean(),
  })
  .strict();
export type TranscriptWordStreamEvent = z.infer<typeof TranscriptWordStreamEventSchema>;

export const TranscriptRollbackAppliedEventSchema = z
  .object({
    event_type: z.literal('transcript.rollback_applied'),
    turn_id: z.string().min(1),
    interrupted_at_ms: z.number().min(0),
    committed_text: z.string(),
    dropped_unspoken_text: z.string(),
    flush_ms: z.number().min(0),
  })
  .strict();
export type TranscriptRollbackAppliedEvent = z.infer<typeof TranscriptRollbackAppliedEventSchema>;

export const IntentDagSnapshotEventSchema = z
  .object({
    event_type: z.literal('intent.dag_snapshot'),
    nodes: z.array(ProtocolIntentNodeSchema),
    active_intent_id: z.string().nullable(),
    queued_count: z.number().int().min(0),
  })
  .strict();
export type IntentDagSnapshotEvent = z.infer<typeof IntentDagSnapshotEventSchema>;

export const ControlConfirmationRequiredEventSchema = z
  .object({
    event_type: z.literal('control.confirmation_required'),
    confirmation_token: z.string().min(1),
    tool_name: z.string().min(1),
    sanitized_args: z.record(z.string(), z.unknown()),
    risk_level: RiskLevelSchema,
    expires_at_ms: z.number().int().min(0),
    human_summary: z.string().min(1),
    intent_id: z.string().nullable().optional(),
  })
  .strict();
export type ControlConfirmationRequiredEvent = z.infer<
  typeof ControlConfirmationRequiredEventSchema
>;

export const ControlBargeInFlushEventSchema = z
  .object({
    event_type: z.literal('control.barge_in_flush'),
    turn_id: z.string().min(1),
    epoch: z.number().int().min(0),
    reason: z.string().min(1),
    flush_ms: z.number().min(0),
  })
  .strict();
export type ControlBargeInFlushEvent = z.infer<typeof ControlBargeInFlushEventSchema>;

export const TelemetryMetricsTickEventSchema = z
  .object({
    event_type: z.literal('telemetry.metrics_tick'),
    vad_prob: z.number().min(0).max(1),
    eou_score: z.number().min(0).max(1),
    interrupt_score: z.number().min(0).max(1.5),
    lip_aperture: z.number().min(0).max(1),
    gaze_aversion: z.number().min(0).max(1),
    ring_buffer_fill_ms: z.number().min(0),
    ttfa_ms: z.number().min(0),
    rtf: z.number().min(0),
    ice_state: IceConnectionStateSchema,
    ws_rtt_ms: z.number().min(0),
  })
  .strict();
export type TelemetryMetricsTickEvent = z.infer<typeof TelemetryMetricsTickEventSchema>;

export const AudioTtsChunkEventSchema = z
  .object({
    event_type: z.literal('audio.tts_chunk'),
    turn_id: z.string().min(1),
    epoch: z.number().int().min(0),
    sample_rate_hz: z.number().int().min(8000).max(48000),
    pcm_b64: z.string().min(1),
    is_final: z.boolean(),
  })
  .strict();
export type AudioTtsChunkEvent = z.infer<typeof AudioTtsChunkEventSchema>;

export const ControlErrorEventSchema = z
  .object({
    event_type: z.literal('control.error'),
    code: z.string().min(1),
    detail: z.string(),
  })
  .strict();
export type ControlErrorEvent = z.infer<typeof ControlErrorEventSchema>;

export const ServerEnvelopeSchema = z.discriminatedUnion('event_type', [
  BotStateChangedEventSchema,
  TranscriptWordStreamEventSchema,
  TranscriptRollbackAppliedEventSchema,
  IntentDagSnapshotEventSchema,
  ControlConfirmationRequiredEventSchema,
  ControlBargeInFlushEventSchema,
  TelemetryMetricsTickEventSchema,
  AudioTtsChunkEventSchema,
  ControlErrorEventSchema,
]);
export type ServerEnvelope = z.infer<typeof ServerEnvelopeSchema>;

// ---- Client -> Server Envelopes ----

export const AudioPcmChunkCommandSchema = z
  .object({
    type: z.literal('audio.pcm_chunk'),
    pcm_b64: z.string().min(1),
    seq: z.number().int().min(0),
    timestamp_ms: z.number().int().min(0),
    transcript_hint: z.string().nullable().optional(),
  })
  .strict();
export type AudioPcmChunkCommand = z.infer<typeof AudioPcmChunkCommandSchema>;

export const VideoKeyframeCommandSchema = z
  .object({
    type: z.literal('video.keyframe'),
    jpeg_b64: z.string().min(1),
    frame_timestamp_ms: z.number().int().min(0),
    width: z.number().int().positive().nullable().optional(),
    height: z.number().int().positive().nullable().optional(),
  })
  .strict();
export type VideoKeyframeCommand = z.infer<typeof VideoKeyframeCommandSchema>;

export const AudioPlaybackAckCommandSchema = z
  .object({
    type: z.literal('audio.playback_ack'),
    turn_id: z.string().min(1),
    played_audio_ms: z.number().min(0),
    client_jitter_ms: z.number().min(0),
  })
  .strict();
export type AudioPlaybackAckCommand = z.infer<typeof AudioPlaybackAckCommandSchema>;

export const ConfirmToolExecutionCommandSchema = z
  .object({
    type: z.literal('control.confirm_tool_execution'),
    confirmation_token: z.string().min(1),
    approved: z.boolean(),
  })
  .strict();
export type ConfirmToolExecutionCommand = z.infer<typeof ConfirmToolExecutionCommandSchema>;

export const BotConfigUpdateCommandSchema = z
  .object({
    type: z.literal('control.bot_config_update'),
    persona_id: z.string().min(1),
    voice_id: z.string().min(1),
    verbosity: BotVerbositySchema,
    interruption_sensitivity: InterruptionSensitivitySchema,
  })
  .strict();
export type BotConfigUpdateCommand = z.infer<typeof BotConfigUpdateCommandSchema>;

export const CallLifecycleCommandSchema = z
  .object({
    type: z.literal('control.call_lifecycle'),
    action: CallLifecycleActionSchema,
  })
  .strict();
export type CallLifecycleCommand = z.infer<typeof CallLifecycleCommandSchema>;

export const UserUtteranceCommandSchema = z
  .object({
    type: z.literal('control.user_utterance'),
    text: z.string().min(1),
    is_post_pause: z.boolean().optional(),
  })
  .strict();
export type UserUtteranceCommand = z.infer<typeof UserUtteranceCommandSchema>;

export const ClientEnvelopeSchema = z.discriminatedUnion('type', [
  AudioPcmChunkCommandSchema,
  VideoKeyframeCommandSchema,
  AudioPlaybackAckCommandSchema,
  ConfirmToolExecutionCommandSchema,
  BotConfigUpdateCommandSchema,
  CallLifecycleCommandSchema,
  UserUtteranceCommandSchema,
]);
export type ClientEnvelope = z.infer<typeof ClientEnvelopeSchema>;

export function parseServerEnvelope(raw: string | unknown): ServerEnvelope {
  const data = typeof raw === 'string' ? JSON.parse(raw) : raw;
  return ServerEnvelopeSchema.parse(data);
}

export function parseClientEnvelope(raw: string | unknown): ClientEnvelope {
  const data = typeof raw === 'string' ? JSON.parse(raw) : raw;
  return ClientEnvelopeSchema.parse(data);
}
