import React from 'react';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { BotPresenceStage } from '../BotPresenceStage';
import { CallControlBar } from '../CallControlBar';
import { DuplexTranscript } from '../DuplexTranscript';
import { IntentQueuePanel } from '../IntentQueuePanel';
import { TelemetryDrawer } from '../TelemetryDrawer';
import { ToolConfirmationModal } from '../ToolConfirmationModal';
import { parseClientEnvelope } from '@/contracts/protocolV2';
import { buildReplayScenario, type ReplayScenarioId } from '@/lib/contractReplaySimulator';
import { useAgentTelemetry } from '@/hooks/useAgentTelemetry';

describe('Track 3 Calling UI Components & Replay Scenarios', () => {
  it('renders spoken, speculative, and struck-through rolled_back words in DuplexTranscript', () => {
    render(
      <DuplexTranscript
        turns={[
          {
            turn_id: 't1',
            speaker: 'bot',
            is_final: true,
            rollback: {
              event_type: 'transcript.rollback_applied',
              turn_id: 't1',
              interrupted_at_ms: 420,
              committed_text: 'Checking cluster [INTERRUPTED_BY_USER]',
              dropped_unspoken_text: 'alpha telemetry',
              flush_ms: 3.2,
            },
            words: [
              { word: 'Checking', start_ms: 0, end_ms: 180, status: 'spoken' },
              { word: 'cluster', start_ms: 180, end_ms: 390, status: 'spoken' },
              { word: 'alpha', start_ms: 390, end_ms: 620, status: 'rolled_back' },
              { word: 'telemetry', start_ms: 620, end_ms: 920, status: 'speculative' },
            ],
          },
        ]}
      />
    );

    expect(screen.getByTestId('rollback-pill')).toHaveTextContent('INTERRUPTED · 3.2ms flush');
    expect(screen.getAllByTestId('spoken-word').map((el) => el.textContent)).toEqual([
      'Checking',
      'cluster',
    ]);
    expect(screen.getByTestId('rolled-back-word')).toHaveClass('line-through');
    expect(screen.getByTestId('speculative-word')).toHaveTextContent('telemetry');
  });

  it('groups IntentQueuePanel by ACTIVE, PENDING, SUPERSEDED, and collapsible RESOLVED', () => {
    render(
      <IntentQueuePanel
        dag={{
          event_type: 'intent.dag_snapshot',
          active_intent_id: 'int_02',
          queued_count: 1,
          nodes: [
            {
              intent_id: 'int_01',
              utterance_span: 'Book Tuesday',
              status: 'SUPERSEDED',
              superseded_by: 'int_02',
              entities: { time_constraint: 'Tuesday' },
              updated_at_ms: 1000,
            },
            {
              intent_id: 'int_02',
              utterance_span: 'make it Thursday',
              status: 'ACTIVE',
              entities: { time_constraint: 'Thursday' },
              updated_at_ms: 2000,
            },
            {
              intent_id: 'int_03',
              utterance_span: 'pull billing logs',
              status: 'PENDING',
              entities: { action: 'check_logs' },
              updated_at_ms: 2100,
            },
            {
              intent_id: 'int_00',
              utterance_span: 'Health check',
              status: 'RESOLVED',
              entities: {},
              updated_at_ms: 500,
            },
          ],
        }}
      />
    );

    expect(screen.getByText('1 queued')).toBeInTheDocument();
    expect(screen.getByTestId('intent-card-int_02')).toHaveTextContent('ACTIVE');
    expect(screen.getByTestId('intent-card-int_03')).toHaveTextContent('PENDING');
    expect(screen.queryByTestId('intent-card-int_00')).not.toBeInTheDocument();

    fireEvent.click(screen.getByText('Resolved (1)'));
    expect(screen.getByTestId('intent-card-int_00')).toHaveTextContent('Health check');
  });

  it('dispatches exact confirmation_token from ToolConfirmationModal', () => {
    const onDecision = vi.fn();
    render(
      <ToolConfirmationModal
        confirmation={{
          event_type: 'control.confirmation_required',
          confirmation_token: 'tok_modal_1234',
          tool_name: 'deploy',
          sanitized_args: { environment: 'production' },
          risk_level: 'critical',
          expires_at_ms: Date.now() + 30_000,
          human_summary: 'Approve prod deploy?',
          intent_id: 'int_dep',
        }}
        onDecision={onDecision}
      />
    );

    fireEvent.click(screen.getByText('Approve Execution'));
    expect(onDecision).toHaveBeenCalledWith('tok_modal_1234', true);
  });

  it('runs all 5 contractReplaySimulator scenarios cleanly through useAgentTelemetry', async () => {
    const scenarios: ReplayScenarioId[] = [
      'normal_greeting_and_turn',
      'backchannel_nod_bypass',
      'pause_override_and_secondary_queue',
      'hard_barge_in_word_rollback',
      'privileged_deploy_confirmation_flow',
    ];

    function Harness() {
      const { telemetry, applyServerEnvelope, handleReplayConfirmation } =
        useAgentTelemetry('test_sess');
      return (
        <div>
          <span data-testid="bot-state">{telemetry.botState}</span>
          <span data-testid="turn-count">{telemetry.turns.length}</span>
          <span data-testid="queued-count">{telemetry.intentDag?.queued_count ?? 0}</span>
          <span data-testid="has-confirm">{String(Boolean(telemetry.pendingConfirmation))}</span>
          <DuplexTranscript turns={telemetry.turns} />
          <TelemetryDrawer
            open={true}
            onClose={() => {}}
            latestMetrics={telemetry.latestMetrics}
            metricsHistory={telemetry.metricsHistory}
            eventLog={telemetry.eventLog}
          />
          <button
            type="button"
            data-testid="approve-btn"
            onClick={() =>
              telemetry.pendingConfirmation &&
              handleReplayConfirmation(telemetry.pendingConfirmation.confirmation_token, true)
            }
          >
            Approve
          </button>
          {scenarios.map((s) => (
            <button
              key={s}
              type="button"
              data-testid={`run-${s}`}
              onClick={() => {
                for (const step of buildReplayScenario(s, 1732801200000)) {
                  applyServerEnvelope(step.envelope);
                }
              }}
            >
              {s}
            </button>
          ))}
        </div>
      );
    }

    render(<Harness />);

    for (const s of scenarios) {
      await act(async () => {
        fireEvent.click(screen.getByTestId(`run-${s}`));
      });
    }

    expect(screen.getByTestId('has-confirm')).toHaveTextContent('true');
    await act(async () => {
      fireEvent.click(screen.getByTestId('approve-btn'));
    });
    expect(screen.getByTestId('has-confirm')).toHaveTextContent('false');
    await waitFor(() => {
      expect(screen.getByTestId('bot-state')).toHaveTextContent('SPEAKING');
    });
  });

  it('handles DuplexTranscript empty state and multi-speaker ordering', () => {
    const { rerender } = render(<DuplexTranscript turns={[]} />);
    expect(screen.getByText(/Start a call or trigger a Replay Scenario/i)).toBeInTheDocument();

    rerender(
      <DuplexTranscript
        turns={[
          {
            turn_id: 'u1',
            speaker: 'user',
            is_final: true,
            words: [{ word: 'Status', start_ms: 0, end_ms: 200, status: 'spoken' }],
          },
          {
            turn_id: 'b1',
            speaker: 'bot',
            is_final: false,
            words: [
              { word: 'Healthy', start_ms: 0, end_ms: 240, status: 'spoken' },
              { word: 'now', start_ms: 240, end_ms: 480, status: 'speculative' },
            ],
          },
        ]}
      />
    );
    expect(screen.getByText('2 turns')).toBeInTheDocument();
    expect(screen.getByText('Caller')).toBeInTheDocument();
    expect(screen.getByText('MYCOM Bot')).toBeInTheDocument();
  });

  it('renders fenced code blocks in DuplexTranscript and retracts aborted empty user turns', () => {
    function CodeAndRetractHarness() {
      const { telemetry, applyServerEnvelope } = useAgentTelemetry('sess_code_test');
      return (
        <div>
          <DuplexTranscript turns={telemetry.turns} />
          <button
            type="button"
            data-testid="emit-ghost-and-retract"
            onClick={() => {
              applyServerEnvelope({
                event_type: 'transcript.word_stream',
                turn_id: 'user_ghost',
                speaker: 'user',
                words: [{ word: 'Thank', start_ms: 0, end_ms: 100, status: 'speculative' }],
                is_final: false,
              });
              applyServerEnvelope({
                event_type: 'transcript.word_stream',
                turn_id: 'user_ghost',
                speaker: 'user',
                words: [],
                is_final: true,
              });
              applyServerEnvelope({
                event_type: 'transcript.word_stream',
                turn_id: 'bot_code',
                speaker: 'bot',
                words: [
                  { word: 'Here', start_ms: 0, end_ms: 100, status: 'spoken' },
                  { word: 'is', start_ms: 100, end_ms: 200, status: 'spoken' },
                  {
                    word: '```python\ndef reverse_list(xs):\n    return xs[::-1]\n```',
                    start_ms: 200,
                    end_ms: 320,
                    status: 'spoken',
                  },
                ],
                is_final: true,
              });
            }}
          >
            Trigger
          </button>
        </div>
      );
    }

    render(<CodeAndRetractHarness />);
    fireEvent.click(screen.getByTestId('emit-ghost-and-retract'));
    expect(screen.queryByText('Thank')).not.toBeInTheDocument();
    expect(screen.getByTestId('code-block')).toHaveTextContent('return xs[::-1]');
    expect(screen.getByRole('button', { name: 'Copy code snippet' })).toBeInTheDocument();
    expect(screen.getByText('1 turn')).toBeInTheDocument();
  });

  it('humanizes raw backend reasons in BotPresenceStage and shows Telemetry empty state + Esc close', () => {
    const onClose = vi.fn();
    render(
      <div>
        <BotPresenceStage
          botState="THINKING"
          stateReason="thinking_pause_hold"
          personaName="Aria (Ops)"
          wsAudioRms={0.2}
        />
        <TelemetryDrawer
          open={true}
          onClose={onClose}
          latestMetrics={null}
          metricsHistory={[]}
          eventLog={[]}
        />
      </div>
    );

    expect(screen.getByTestId('bot-state-badge')).toHaveTextContent('THINKING · Reasoning');
    expect(screen.getByText('Holding floor during thinking pause')).toBeInTheDocument();
    expect(screen.getByText(/No Protocol v2 envelopes captured yet/i)).toBeInTheDocument();

    fireEvent.keyDown(window, { key: 'Escape' });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('renders entity chips and superseded pointers cleanly in IntentQueuePanel', () => {
    render(
      <IntentQueuePanel
        dag={{
          event_type: 'intent.dag_snapshot',
          active_intent_id: 'int_b',
          queued_count: 1,
          nodes: [
            {
              intent_id: 'int_a',
              utterance_span: 'Tuesday morning',
              status: 'SUPERSEDED',
              superseded_by: 'int_b',
              entities: { time_constraint: 'Tuesday' },
              updated_at_ms: 1000,
            },
            {
              intent_id: 'int_b',
              utterance_span: 'make it Thursday',
              status: 'ACTIVE',
              entities: { time_constraint: 'Thursday', action: 'book_flight' },
              updated_at_ms: 2000,
            },
            {
              intent_id: 'int_c',
              utterance_span: 'pull billing logs',
              status: 'PENDING',
              entities: { action: 'check_logs' },
              updated_at_ms: 2100,
            },
          ],
        }}
      />
    );

    expect(screen.getByTestId('intent-card-int_b')).toHaveTextContent('time_constraint: Thursday');
    expect(screen.getByTestId('intent-card-int_a')).toHaveTextContent('-> int_b');
    expect(screen.getByText('Queued (1)')).toBeInTheDocument();
  });

  it('blocks Approval on expired confirmation_token and supports Reject in ToolConfirmationModal', () => {
    const onDecision = vi.fn();
    const { rerender } = render(
      <ToolConfirmationModal
        confirmation={{
          event_type: 'control.confirmation_required',
          confirmation_token: 'tok_active_99',
          tool_name: 'deploy',
          sanitized_args: { environment: 'prod', canary: '10%' },
          risk_level: 'high',
          expires_at_ms: Date.now() + 20_000,
          human_summary: 'Deploy canary to prod?',
          intent_id: 'int_01',
        }}
        onDecision={onDecision}
      />
    );

    expect(screen.getByText('Deploy canary to prod?')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Reject' }));
    expect(onDecision).toHaveBeenCalledWith('tok_active_99', false);

    rerender(
      <ToolConfirmationModal
        confirmation={{
          event_type: 'control.confirmation_required',
          confirmation_token: 'tok_stale_00',
          tool_name: 'deploy',
          sanitized_args: { environment: 'prod' },
          risk_level: 'high',
          expires_at_ms: Date.now() - 5000,
          human_summary: 'Expired token modal',
          intent_id: 'int_02',
        }}
        onDecision={onDecision}
      />
    );

    expect(screen.getByText('high · EXPIRED')).toBeInTheDocument();
    const approveBtn = screen.getByRole('button', { name: 'Approve Execution' });
    expect(approveBtn).toBeDisabled();
    fireEvent.click(approveBtn);
    expect(onDecision).not.toHaveBeenCalledWith('tok_stale_00', true);
  });

  it('renders TelemetryDrawer collapsed vs open with sparklines and raw envelopes', () => {
    const onClose = vi.fn();
    const sampleMetric = (ttfa: number) => ({
      event_type: 'telemetry.metrics_tick' as const,
      vad_prob: 0.72,
      eou_score: 0.85,
      interrupt_score: 0.14,
      lip_aperture: 0.21,
      gaze_aversion: 0.05,
      ring_buffer_fill_ms: 140,
      ttfa_ms: ttfa,
      rtf: 1.91,
      ice_state: 'local_ws' as const,
      ws_rtt_ms: 8.4,
    });

    const { rerender, container } = render(
      <TelemetryDrawer
        open={false}
        onClose={onClose}
        latestMetrics={null}
        metricsHistory={[]}
        eventLog={[]}
      />
    );
    expect(screen.queryByLabelText('Engineering Telemetry Drawer')).not.toBeInTheDocument();

    rerender(
      <TelemetryDrawer
        open={true}
        onClose={onClose}
        latestMetrics={sampleMetric(42.5)}
        metricsHistory={[sampleMetric(60.0), sampleMetric(42.5)]}
        eventLog={[sampleMetric(42.5)]}
      />
    );
    expect(screen.getByLabelText('Engineering Telemetry Drawer')).toBeInTheDocument();
    expect(screen.getByText('42.5 ms')).toBeInTheDocument();
    expect(screen.getByText('1.91x')).toBeInTheDocument();
    expect(container.querySelectorAll('polyline').length).toBeGreaterThanOrEqual(5);

    fireEvent.click(screen.getByLabelText('Close Telemetry Drawer'));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('dispatches valid control.bot_config_update and post-pause utterance from CallControlBar', () => {
    const dispatchedConfig = vi.fn();
    const onSendText = vi.fn();
    const onRunScenario = vi.fn();
    const onNewSession = vi.fn();
    const voiceMap: Record<string, string> = {
      aria_ops: 'af_heart',
      dev_copilot: 'am_adam',
      concierge_warm: 'bf_emma',
    };

    const { rerender } = render(
      <CallControlBar
        mode="live"
        inCall={true}
        micEnabled={true}
        camEnabled={false}
        inputLevel={0.25}
        personaId="aria_ops"
        verbosity="concise"
        sensitivity="medium"
        onStartCall={() => {}}
        onEndCall={() => {}}
        onToggleMic={() => {}}
        onToggleCam={() => {}}
        onManualBargeIn={() => {}}
        onUpdateBotConfig={(p, v, s) => {
          const env = parseClientEnvelope({
            type: 'control.bot_config_update',
            persona_id: p,
            voice_id: voiceMap[p] ?? 'af_heart',
            verbosity: v,
            interruption_sensitivity: s,
          });
          dispatchedConfig(env);
        }}
        onSendTextUtterance={onSendText}
        onRunReplayScenario={onRunScenario}
        onNewSession={onNewSession}
      />
    );

    fireEvent.change(screen.getByLabelText('Bot Persona'), { target: { value: 'dev_copilot' } });
    expect(dispatchedConfig).toHaveBeenLastCalledWith({
      type: 'control.bot_config_update',
      persona_id: 'dev_copilot',
      voice_id: 'am_adam',
      verbosity: 'concise',
      interruption_sensitivity: 'medium',
    });

    fireEvent.change(screen.getByLabelText('Interruption Sensitivity'), { target: { value: 'high' } });
    expect(dispatchedConfig).toHaveBeenLastCalledWith({
      type: 'control.bot_config_update',
      persona_id: 'aria_ops',
      voice_id: 'af_heart',
      verbosity: 'concise',
      interruption_sensitivity: 'high',
    });

    fireEvent.change(screen.getByLabelText('Bot Verbosity'), { target: { value: 'detailed' } });
    expect(dispatchedConfig).toHaveBeenLastCalledWith({
      type: 'control.bot_config_update',
      persona_id: 'aria_ops',
      voice_id: 'af_heart',
      verbosity: 'detailed',
      interruption_sensitivity: 'medium',
    });

    fireEvent.click(screen.getByLabelText('New Session'));
    expect(onNewSession).toHaveBeenCalledTimes(1);

    const input = screen.getByPlaceholderText(/Send spoken\/text test turn/i);
    fireEvent.change(input, { target: { value: 'Check node beta memory' } });
    fireEvent.click(screen.getByRole('checkbox'));
    fireEvent.click(screen.getByRole('button', { name: 'Send' }));
    expect(onSendText).toHaveBeenCalledWith('Check node beta memory', true);

    rerender(
      <CallControlBar
        mode="replay"
        inCall={false}
        micEnabled={false}
        camEnabled={false}
        inputLevel={0}
        personaId="aria_ops"
        verbosity="concise"
        sensitivity="medium"
        onStartCall={() => {}}
        onEndCall={() => {}}
        onToggleMic={() => {}}
        onToggleCam={() => {}}
        onManualBargeIn={() => {}}
        onUpdateBotConfig={() => {}}
        onSendTextUtterance={() => {}}
        onRunReplayScenario={onRunScenario}
      />
    );
    fireEvent.change(screen.getByLabelText('Replay Scenario'), {
      target: { value: 'pause_override_and_secondary_queue' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Run Scenario' }));
    expect(onRunScenario).toHaveBeenCalledWith('pause_override_and_secondary_queue');
  });
});
