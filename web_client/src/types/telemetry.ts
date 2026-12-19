export type TurnClassification =
  | 'BACKCHANNEL'
  | 'THINKING_PAUSE'
  | 'SOFT_CORRECTION'
  | 'HARD_BARGE_IN'
  | 'END_OF_TURN';

export type ActionDirective =
  | 'CONTINUE_AGENT_PLAYBACK'
  | 'TRIGGER_SPECULATIVE_PREFETCH'
  | 'RECONCILE_SOFT_CORRECTION'
  | 'FLUSH_AUDIO_AND_ROLLBACK'
  | 'PROMOTE_SPECULATIVE_STREAM';

export type PitchContour =
  | 'FLAT_AFFIRMATIVE'
  | 'FALLING_TERMINAL'
  | 'RISING_INTERROGATIVE'
  | 'SILENT';

export interface ArbitrationSignals {
  vad_prob: number;
  speech_duration_ms: number;
  pitch_contour: PitchContour;
  eou_semantic_prob: number;
  lip_aperture_ratio: number;
  gaze_averted: boolean;
  head_nod_detected: boolean;
  rel_energy: number;
  interrupt_score: number;
  eot_score: number;
}

export interface TurnArbitrationDecision {
  event_type: 'TURN_ARBITRATION_DECISION';
  timestamp_ms: number;
  classification: TurnClassification;
  confidence: number;
  signals: ArbitrationSignals;
  action_directive: ActionDirective;
}

export type GenerationState =
  | 'IDLE'
  | 'PREFETCHING'
  | 'STREAMING'
  | 'COMPLETED'
  | 'INTERRUPTED'
  | 'RECOVERED';

export interface SpeculativeToken {
  idx: number;
  word: string;
  start_ms: number;
  end_ms: number;
  committed: boolean;
}

export interface DualHorizonState {
  event_type: 'DUAL_HORIZON_STATE';
  turn_id: string;
  generation_state: GenerationState;
  played_audio_ms: number;
  speculative_tokens: SpeculativeToken[];
  committed_transcript_after_rollback: string;
  rolled_back_words: string[];
  recovery_available: boolean;
}

export type IntentStatus = 'PENDING' | 'ACTIVE' | 'SUPERSEDED' | 'RESOLVED';

export interface IntentNode {
  intent_id: string;
  utterance_span: string;
  status: IntentStatus;
  priority: number;
  superseded_by: string | null;
  depends_on: string[];
  entities: Record<string, unknown>;
  timestamp_ms: number;
}

export interface EpisodicIntentDAG {
  event_type: 'INTENT_DAG_UPDATE';
  session_id: string;
  dag_version: number;
  nodes: IntentNode[];
}

export interface LatencyTelemetry {
  event_type: 'LATENCY_TELEMETRY';
  turn_id: string;
  media_ingest_ms: number;
  arbitration_ms: number;
  streaming_asr_ms: number;
  intent_dag_ms: number;
  llm_ttft_ms: number;
  tts_ttfb_ms: number;
  total_turnaround_ms: number;
  barge_in_flush_ms: number;
  speculative_cache_hit: boolean;
  timestamp_ms: number;
}

export interface BargeInFlushEvent {
  event_type: 'BARGE_IN_FLUSH';
  session_id: string;
  flush_duration_ms: number;
  dropped_audio_ms: number;
  played_audio_ms: number;
  effective_heard_ms: number;
  new_epoch: number;
}

export interface AgentAudioChunkEvent {
  event_type: 'AGENT_AUDIO_CHUNK';
  session_id: string;
  turn_id: string;
  epoch: number;
  sample_rate_hz: number;
  pcm_b64: string;
  is_final: boolean;
}

export interface ConfirmationRequiredEvent {
  event_type: 'CONFIRMATION_REQUIRED';
  intent_id: string;
  tool_name: string;
  entities: Record<string, unknown>;
  confirmation_token: string;
  message: string;
}

export interface AgentErrorEvent {
  event_type: 'ERROR';
  code: string;
  detail: string;
}

export type AgentTelemetryPayload =
  | TurnArbitrationDecision
  | DualHorizonState
  | EpisodicIntentDAG
  | LatencyTelemetry
  | BargeInFlushEvent
  | AgentAudioChunkEvent
  | ConfirmationRequiredEvent
  | AgentErrorEvent;
