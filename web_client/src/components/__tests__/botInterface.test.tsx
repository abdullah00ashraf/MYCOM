import React from 'react';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { DuplexTranscript } from '../DuplexTranscript';
import { IntentQueuePanel } from '../IntentQueuePanel';
import { TelemetryDrawer } from '../TelemetryDrawer';
import { ToolConfirmationModal } from '../ToolConfirmationModal';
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
});
