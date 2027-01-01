import { existsSync, readFileSync } from 'node:fs';
import { defineConfig, devices } from '@playwright/test';

/**
 * WSL hosts (WSLg) can leave Chromium with a compositor that never fires
 * requestAnimationFrame, so Playwright's "visible, enabled and stable" waits
 * time out on every click. These two flags restore animation frames there;
 * CI runners are not WSL and launch unmodified.
 *
 * Override: NOVACRON_E2E_GPU_FLAGS=0 disables, =1 forces the flags anywhere.
 */
function wslGpuWorkaroundArgs(): string[] {
  const mode = process.env.NOVACRON_E2E_GPU_FLAGS;
  if (mode === '0') return [];
  const isWsl =
    process.platform === 'linux' &&
    existsSync('/proc/version') &&
    readFileSync('/proc/version', 'utf8').toLowerCase().includes('microsoft');
  return mode === '1' || isWsl ? ['--disable-gpu-compositing', '--disable-software-rasterizer'] : [];
}

/**
 * Playwright configuration for the NovaCron browser suite (tests/e2e).
 *
 * The frontend is started outside Playwright (see tests/e2e/README.md and
 * .github/workflows/e2e-tests.yml): PLAYWRIGHT_BASE_URL names it.
 *
 * - canonical-release-smoke.spec.ts answers every API call from route mocks.
 * - live-stack.spec.ts talks to a real api-server and Postgres; it skips unless
 *   NOVACRON_E2E_LIVE=1.
 */
export default defineConfig({
  testDir: './tests/e2e',
  testMatch: '**/*.spec.ts',
  timeout: 60_000,
  expect: { timeout: 10_000 },
  fullyParallel: false,
  forbidOnly: !!process.env.CI,
  // No retries: a flaky browser test is a bug to fix, not to hide.
  retries: 0,
  workers: 1,
  reporter: [
    ['list'],
    ['html', { outputFolder: 'tests/e2e/reports/html', open: 'never' }],
    ...(process.env.GITHUB_ACTIONS ? [['github'] as ['github']] : []),
  ],
  use: {
    baseURL: process.env.PLAYWRIGHT_BASE_URL || 'http://127.0.0.1:3000',
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    video: 'retain-on-failure',
    navigationTimeout: 20_000,
    actionTimeout: 10_000,
    viewport: { width: 1280, height: 720 },
    locale: 'en-US',
    timezoneId: 'UTC',
  },
  projects: [
    {
      name: 'chromium',
      use: {
        ...devices['Desktop Chrome'],
        launchOptions: { args: wslGpuWorkaroundArgs() },
      },
    },
  ],
  outputDir: 'tests/e2e/reports/artifacts',
});
