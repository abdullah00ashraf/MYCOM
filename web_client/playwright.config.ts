import path from 'node:path';
import { defineConfig, devices } from '@playwright/test';

const repoRoot = path.resolve(__dirname, '..');
const pythonExe = path.join(repoRoot, '.venv', 'Scripts', 'python.exe');

const webPort = process.env.PLAYWRIGHT_WEB_PORT ?? '3100';
const webBaseUrl = `http://localhost:${webPort}`;

export default defineConfig({
  testDir: './e2e',
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 60_000,
  expect: {
    timeout: 15_000,
  },
  reporter: [['list'], ['html', { open: 'never' }]],
  use: {
    baseURL: webBaseUrl,
    trace: 'on-first-retry',
    permissions: ['microphone'],
    launchOptions: {
      args: [
        '--use-fake-ui-for-media-stream',
        '--use-fake-device-for-media-stream',
        '--autoplay-policy=no-user-gesture-required',
      ],
    },
  },
  projects: [
    {
      name: 'chromium',
      use: { ...devices['Desktop Chrome'] },
    },
  ],
  webServer: [
    {
      command: `"${pythonExe}" -m uvicorn services.agent_core.main:app --host 127.0.0.1 --port 8091`,
      cwd: repoRoot,
      url: 'http://127.0.0.1:8091/health',
      reuseExistingServer: !process.env.CI,
      timeout: 120_000,
      env: {
        ...process.env,
        ENV: 'development',
        ENABLE_LIVE_TTS_LOAD: 'true',
        INFERENCE_NUM_THREADS: '2',
        TTS_OV_DEVICE: 'auto',
        ALLOWED_ORIGINS: `${webBaseUrl},http://127.0.0.1:${webPort},http://localhost:3000,http://127.0.0.1:3000`,
      },
    },
    {
      command: `npm run dev -- --port ${webPort}`,
      cwd: __dirname,
      url: webBaseUrl,
      reuseExistingServer: !process.env.CI,
      timeout: 120_000,
      env: {
        ...process.env,
        NEXT_PUBLIC_WS_BASE: 'ws://127.0.0.1:8091',
        NEXT_PUBLIC_API_BASE: 'http://127.0.0.1:8091',
      },
    },
  ],
});
