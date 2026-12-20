import { expect, test, type Page } from '@playwright/test';

function trackBrowserErrors(page: Page) {
  const errors: string[] = [];
  page.on('pageerror', (err) => errors.push(`pageerror: ${err.message}`));
  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      errors.push(`console.error: ${msg.text()}`);
    }
  });
  return errors;
}

async function runReplay(page: Page, scenarioId: string) {
  await page.goto('/');
  await page.getByRole('button', { name: 'Replay Demo' }).click();
  await page.getByLabel('Replay Scenario').selectOption(scenarioId);
  await page.getByRole('button', { name: 'Run Scenario' }).click();
}

test.describe('Contract Replay Demo Scenarios (Real Chromium)', () => {
  test('1. normal_greeting_and_turn transitions GREETING -> LISTENING -> THINKING -> SPEAKING', async ({ page }) => {
    const errors = trackBrowserErrors(page);
    await runReplay(page, 'normal_greeting_and_turn');

    const badge = page.getByTestId('bot-state-badge');
    await expect(badge).toContainText('GREETING');
    await expect(badge).toContainText('LISTENING');
    await expect(badge).toContainText('THINKING');
    await expect(badge).toContainText('SPEAKING');

    const transcript = page.getByLabel('Live Duplex Transcript');
    await expect(transcript).toContainText('Node');
    await expect(transcript).toContainText('alpha');
    await expect(transcript).toContainText('healthy.');
    expect(errors).toEqual([]);
  });

  test('2. backchannel_nod_bypass displays BACKCHANNEL_ACK with zero rollback strikethrough', async ({ page }) => {
    const errors = trackBrowserErrors(page);
    await runReplay(page, 'backchannel_nod_bypass');

    const badge = page.getByTestId('bot-state-badge');
    await expect(badge).toContainText('BACKCHANNEL_ACK');
    await expect(badge).toContainText('SPEAKING');

    await expect(page.getByTestId('rollback-pill')).toHaveCount(0);
    await expect(page.getByTestId('rolled-back-word')).toHaveCount(0);
    await expect(page.getByLabel('Live Duplex Transcript')).toContainText('percent.');
    expect(errors).toEqual([]);
  });

  test('3. pause_override_and_secondary_queue supersedes Tuesday, activates Thursday, queues billing', async ({
    page,
  }) => {
    const errors = trackBrowserErrors(page);
    await runReplay(page, 'pause_override_and_secondary_queue');

    const card1 = page.getByTestId('intent-card-int_01');
    const card2 = page.getByTestId('intent-card-int_02');
    const card3 = page.getByTestId('intent-card-int_03');

    await expect(card1).toContainText('SUPERSEDED');
    await expect(card1).toContainText('Tuesday');
    await expect(card2).toContainText('ACTIVE');
    await expect(card2).toContainText('Thursday');
    await expect(card3).toContainText('PENDING');
    await expect(card3).toContainText('billing error logs');
    expect(errors).toEqual([]);
  });

  test('4. hard_barge_in_word_rollback renders line-through dropped words and INTERRUPTED flush pill', async ({
    page,
  }) => {
    const errors = trackBrowserErrors(page);
    await runReplay(page, 'hard_barge_in_word_rollback');

    const pill = page.getByTestId('rollback-pill');
    await expect(pill).toContainText('INTERRUPTED');
    await expect(pill).toContainText('3.2ms flush');

    const rolledWords = page.getByTestId('rolled-back-word');
    await expect(rolledWords).toHaveCount(3);
    await expect(rolledWords.first()).toHaveClass(/line-through/);
    await expect(page.getByTestId('spoken-word')).toHaveCount(2);
    expect(errors).toEqual([]);
  });

  test('5. privileged_deploy_confirmation_flow opens ToolConfirmationModal and closes after approval', async ({
    page,
  }) => {
    const errors = trackBrowserErrors(page);
    await runReplay(page, 'privileged_deploy_confirmation_flow');

    const dialog = page.getByRole('dialog', { name: 'Out-of-Band Tool Approval Required' });
    await expect(dialog).toBeVisible();
    await expect(dialog).toContainText('critical');
    await expect(dialog).toContainText('deploy');

    await page.getByRole('button', { name: 'Approve Execution' }).click();
    await expect(dialog).toBeHidden();
    await expect(page.getByLabel('Live Duplex Transcript')).toContainText('Deployment queued for production.');
    expect(errors).toEqual([]);
  });
});
