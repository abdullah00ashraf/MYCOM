import { type ServerEnvelope, parseServerEnvelope } from '@/contracts/protocolV2';

export type ReplayScenarioId =
  | 'normal_greeting_and_turn'
  | 'backchannel_nod_bypass'
  | 'pause_override_and_secondary_queue'
  | 'hard_barge_in_word_rollback'
  | 'privileged_deploy_confirmation_flow';

export interface ReplayStep {
  delayMs: number;
  envelope: ServerEnvelope;
}

export function buildReplayScenario(scenario: ReplayScenarioId, nowMs = Date.now()): ReplayStep[] {
  const mk = (offset: number, raw: unknown): ReplayStep => ({
    delayMs: offset,
    envelope: parseServerEnvelope(raw),
  });

  switch (scenario) {
    case 'normal_greeting_and_turn':
      return [
        mk(0, {
          event_type: 'bot.state_changed',
          state: 'GREETING',
          reason: 'call_started',
          turn_id: 'turn_greet',
          timestamp_ms: nowMs,
          audio_rms: 0.25,
        }),
        mk(80, {
          event_type: 'transcript.word_stream',
          turn_id: 'turn_greet',
          speaker: 'bot',
          words: [
            { word: 'Hey,', start_ms: 0, end_ms: 140, status: 'spoken' },
            { word: "I'm", start_ms: 140, end_ms: 280, status: 'spoken' },
            { word: 'listening.', start_ms: 280, end_ms: 520, status: 'spoken' },
          ],
          is_final: true,
        }),
        mk(220, {
          event_type: 'bot.state_changed',
          state: 'LISTENING',
          reason: 'awaiting_user',
          turn_id: 'turn_greet',
          timestamp_ms: nowMs + 220,
          audio_rms: 0,
        }),
        mk(300, {
          event_type: 'transcript.word_stream',
          turn_id: 'user_01',
          speaker: 'user',
          words: [
            { word: 'Check', start_ms: 0, end_ms: 120, status: 'spoken' },
            { word: 'server', start_ms: 120, end_ms: 280, status: 'spoken' },
            { word: 'alpha.', start_ms: 280, end_ms: 480, status: 'spoken' },
          ],
          is_final: true,
        }),
        mk(420, {
          event_type: 'bot.state_changed',
          state: 'THINKING',
          reason: 'reconciling_turn',
          turn_id: 'turn_01',
          timestamp_ms: nowMs + 420,
          audio_rms: 0,
        }),
        mk(500, {
          event_type: 'intent.dag_snapshot',
          nodes: [
            {
              intent_id: 'int_01',
              utterance_span: 'Check server alpha',
              status: 'ACTIVE',
              entities: { target_node: 'node_alpha', action: 'check_logs' },
              updated_at_ms: nowMs + 500,
            },
          ],
          active_intent_id: 'int_01',
          queued_count: 0,
        }),
        mk(640, {
          event_type: 'bot.state_changed',
          state: 'SPEAKING',
          reason: 'grounded_reply',
          turn_id: 'turn_01',
          timestamp_ms: nowMs + 640,
          audio_rms: 0.38,
        }),
        mk(700, {
          event_type: 'transcript.word_stream',
          turn_id: 'turn_01',
          speaker: 'bot',
          words: [
            { word: 'Node', start_ms: 0, end_ms: 150, status: 'spoken' },
            { word: 'alpha', start_ms: 150, end_ms: 350, status: 'spoken' },
            { word: 'is', start_ms: 350, end_ms: 470, status: 'spoken' },
            { word: 'healthy.', start_ms: 470, end_ms: 720, status: 'spoken' },
          ],
          is_final: true,
        }),
        mk(760, {
          event_type: 'telemetry.metrics_tick',
          vad_prob: 0.88,
          eou_score: 0.84,
          interrupt_score: 0.12,
          lip_aperture: 0.18,
          gaze_aversion: 0.08,
          ring_buffer_fill_ms: 0,
          ttfa_ms: 138,
          rtf: 1.72,
          ice_state: 'connected',
          ws_rtt_ms: 12,
        }),
      ];

    case 'backchannel_nod_bypass':
      return [
        mk(0, {
          event_type: 'bot.state_changed',
          state: 'SPEAKING',
          reason: 'explaining_metrics',
          turn_id: 'turn_bc',
          timestamp_ms: nowMs,
          audio_rms: 0.34,
        }),
        mk(80, {
          event_type: 'transcript.word_stream',
          turn_id: 'turn_bc',
          speaker: 'bot',
          words: [
            { word: 'Memory', start_ms: 0, end_ms: 190, status: 'spoken' },
            { word: 'stays', start_ms: 190, end_ms: 360, status: 'spoken' },
            { word: 'at', start_ms: 360, end_ms: 450, status: 'speculative' },
            { word: 'sixty', start_ms: 450, end_ms: 680, status: 'speculative' },
            { word: 'percent.', start_ms: 680, end_ms: 920, status: 'speculative' },
          ],
          is_final: false,
        }),
        mk(160, {
          event_type: 'bot.state_changed',
          state: 'BACKCHANNEL_ACK',
          reason: 'user_uh_huh_nod',
          turn_id: 'turn_bc',
          timestamp_ms: nowMs + 160,
          audio_rms: 0.32,
        }),
        mk(440, {
          event_type: 'bot.state_changed',
          state: 'SPEAKING',
          reason: 'continue_without_flush',
          turn_id: 'turn_bc',
          timestamp_ms: nowMs + 440,
          audio_rms: 0.36,
        }),
        mk(520, {
          event_type: 'transcript.word_stream',
          turn_id: 'turn_bc',
          speaker: 'bot',
          words: [
            { word: 'Memory', start_ms: 0, end_ms: 190, status: 'spoken' },
            { word: 'stays', start_ms: 190, end_ms: 360, status: 'spoken' },
            { word: 'at', start_ms: 360, end_ms: 450, status: 'spoken' },
            { word: 'sixty', start_ms: 450, end_ms: 680, status: 'spoken' },
            { word: 'percent.', start_ms: 680, end_ms: 920, status: 'spoken' },
          ],
          is_final: true,
        }),
      ];

    case 'pause_override_and_secondary_queue':
      return [
        mk(0, {
          event_type: 'intent.dag_snapshot',
          nodes: [
            {
              intent_id: 'int_01',
              utterance_span: 'Book it for Tuesday',
              status: 'ACTIVE',
              entities: { time_constraint: 'Tuesday', action: 'book_flight' },
              updated_at_ms: nowMs,
            },
          ],
          active_intent_id: 'int_01',
          queued_count: 0,
        }),
        mk(100, {
          event_type: 'bot.state_changed',
          state: 'THINKING',
          reason: 'thinking_pause_hold',
          turn_id: 'turn_pause',
          timestamp_ms: nowMs + 100,
          audio_rms: 0.05,
        }),
        mk(240, {
          event_type: 'intent.dag_snapshot',
          nodes: [
            {
              intent_id: 'int_01',
              utterance_span: 'Book it for Tuesday',
              status: 'SUPERSEDED',
              superseded_by: 'int_02',
              entities: { time_constraint: 'Tuesday', action: 'book_flight' },
              updated_at_ms: nowMs + 240,
            },
            {
              intent_id: 'int_02',
              utterance_span: 'actually make it Thursday',
              status: 'ACTIVE',
              entities: { time_constraint: 'Thursday', action: 'book_flight' },
              updated_at_ms: nowMs + 240,
            },
            {
              intent_id: 'int_03',
              utterance_span: 'pull the billing error logs',
              status: 'PENDING',
              depends_on: ['int_02'],
              entities: { action: 'check_logs' },
              updated_at_ms: nowMs + 240,
            },
          ],
          active_intent_id: 'int_02',
          queued_count: 1,
        }),
        mk(320, {
          event_type: 'transcript.word_stream',
          turn_id: 'turn_pause',
          speaker: 'bot',
          words: [
            { word: 'Switching', start_ms: 0, end_ms: 210, status: 'spoken' },
            { word: 'to', start_ms: 210, end_ms: 310, status: 'spoken' },
            { word: 'Thursday,', start_ms: 310, end_ms: 620, status: 'spoken' },
            { word: 'and', start_ms: 620, end_ms: 720, status: 'spoken' },
            { word: 'billing', start_ms: 720, end_ms: 950, status: 'spoken' },
            { word: 'logs', start_ms: 950, end_ms: 1120, status: 'spoken' },
            { word: 'are', start_ms: 1120, end_ms: 1210, status: 'spoken' },
            { word: 'queued.', start_ms: 1210, end_ms: 1450, status: 'spoken' },
          ],
          is_final: true,
        }),
      ];

    case 'hard_barge_in_word_rollback':
      return [
        mk(0, {
          event_type: 'bot.state_changed',
          state: 'SPEAKING',
          reason: 'tts_streaming',
          turn_id: 'turn_barge',
          timestamp_ms: nowMs,
          audio_rms: 0.42,
        }),
        mk(80, {
          event_type: 'transcript.word_stream',
          turn_id: 'turn_barge',
          speaker: 'bot',
          words: [
            { word: 'Checking', start_ms: 0, end_ms: 240, status: 'spoken' },
            { word: 'cluster', start_ms: 240, end_ms: 480, status: 'spoken' },
            { word: 'node', start_ms: 480, end_ms: 700, status: 'speculative' },
            { word: 'alpha', start_ms: 700, end_ms: 980, status: 'speculative' },
            { word: 'telemetry.', start_ms: 980, end_ms: 1380, status: 'speculative' },
          ],
          is_final: false,
        }),
        mk(220, {
          event_type: 'control.barge_in_flush',
          turn_id: 'turn_barge',
          epoch: 2,
          reason: 'HARD_BARGE_IN',
          flush_ms: 3.2,
        }),
        mk(240, {
          event_type: 'bot.state_changed',
          state: 'RECOVERING_BARGE_IN',
          reason: 'barge_in_flush',
          turn_id: 'turn_barge',
          timestamp_ms: nowMs + 240,
          audio_rms: 0.0,
        }),
        mk(260, {
          event_type: 'transcript.rollback_applied',
          turn_id: 'turn_barge',
          interrupted_at_ms: 490.0,
          committed_text: 'Checking cluster [INTERRUPTED_BY_USER]',
          dropped_unspoken_text: 'node alpha telemetry.',
          flush_ms: 3.2,
        }),
        mk(360, {
          event_type: 'bot.state_changed',
          state: 'LISTENING',
          reason: 'awaiting_pivot',
          turn_id: 'turn_barge',
          timestamp_ms: nowMs + 360,
          audio_rms: 0.14,
        }),
      ];

    case 'privileged_deploy_confirmation_flow':
      return [
        mk(0, {
          event_type: 'transcript.word_stream',
          turn_id: 'user_sec',
          speaker: 'user',
          words: [
            { word: 'Deploy', start_ms: 0, end_ms: 180, status: 'spoken' },
            { word: 'to', start_ms: 180, end_ms: 260, status: 'spoken' },
            { word: 'production.', start_ms: 260, end_ms: 560, status: 'spoken' },
          ],
          is_final: true,
        }),
        mk(100, {
          event_type: 'bot.state_changed',
          state: 'AWAITING_CONFIRMATION',
          reason: 'privileged_deploy_gate',
          turn_id: 'turn_sec',
          timestamp_ms: nowMs + 100,
          audio_rms: 0.2,
        }),
        mk(140, {
          event_type: 'control.confirmation_required',
          confirmation_token: 'tok_replay_demo_9911',
          tool_name: 'deploy',
          sanitized_args: { environment: 'production', target_node: 'node_alpha' },
          risk_level: 'critical',
          expires_at_ms: nowMs + 60000,
          human_summary: 'Approve production deploy on node_alpha? Spoken approval is disabled.',
          intent_id: 'int_sec',
        }),
      ];
  }
}
