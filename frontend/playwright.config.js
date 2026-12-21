import { defineConfig, devices } from '@playwright/test';

const e2eDatabaseUrl = process.env.E2E_DATABASE_URL || '';

export default defineConfig({
  testDir: './e2e',
  fullyParallel: false,
  retries: 0,
  reporter: [['list']],
  use: {
    baseURL: 'http://127.0.0.1:15173',
    channel: 'chrome',
    trace: 'retain-on-failure',
  },
  projects: [{ name: 'desktop-chrome', use: { ...devices['Desktop Chrome'] } }],
  webServer: [
    {
      command: 'PYTHONPATH=src .venv/bin/alembic upgrade head && PYTHONPATH=src .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 18000',
      url: 'http://127.0.0.1:18000/health',
      cwd: '..',
      env: { DATABASE_URL: e2eDatabaseUrl, BOOTSTRAP_ADMIN_TOKEN: 'playwright-bootstrap-token-for-local-e2e-2026', CORS_ALLOWED_ORIGINS: 'http://127.0.0.1:15173' },
      reuseExistingServer: false,
      timeout: 120_000,
    },
    {
      command: 'VITE_API_BASE_URL=http://127.0.0.1:18000 npm run dev -- --host 127.0.0.1 --port 15173',
      url: 'http://127.0.0.1:15173',
      reuseExistingServer: false,
      timeout: 120_000,
    },
  ],
});
