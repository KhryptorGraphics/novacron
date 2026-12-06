import { expect, request as playwrightRequest, test, type APIRequestContext, type Page } from '@playwright/test';

/**
 * Browser journey against a REAL api-server and Postgres: nothing is mocked.
 *
 * Preconditions (tests/e2e/README.md, .github/workflows/e2e-tests.yml):
 * - Postgres migrated with database/migrations and seeded with
 *   database/seeds/01_organizations.sql, 02_users.sql and
 *   tests/e2e/fixtures/live-usage.sql;
 * - api-server listening on NOVACRON_E2E_API_URL with NOVACRON_RATE_PER_MIGRATION > 0;
 * - the frontend built with NEXT_PUBLIC_API_URL = NOVACRON_E2E_API_URL and
 *   served at PLAYWRIGHT_BASE_URL.
 */

const live = process.env.NOVACRON_E2E_LIVE === '1';
const apiURL = process.env.NOVACRON_E2E_API_URL || 'http://127.0.0.1:8090';
const adminEmail = process.env.NOVACRON_E2E_ADMIN_EMAIL || 'admin@novacron.io';
const adminPassword = process.env.NOVACRON_E2E_ADMIN_PASSWORD || 'Password123!';
// The seeded admin's organization (database/seeds/01_organizations.sql).
const adminOrgID = 'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11';

test.skip(!live, 'needs NOVACRON_E2E_LIVE=1 and a running api-server, Postgres and frontend (tests/e2e/README.md)');
test.describe.configure({ mode: 'serial' });

type Login = { token: string; user: { email: string } };

async function apiLogin(): Promise<{ api: APIRequestContext; token: string }> {
  const anonymous = await playwrightRequest.newContext({ baseURL: apiURL });
  const response = await anonymous.post('/api/auth/login', { data: { email: adminEmail, password: adminPassword } });
  expect(response.status(), await response.text()).toBe(200);
  const body = (await response.json()) as Login;
  await anonymous.dispose();
  const api = await playwrightRequest.newContext({
    baseURL: apiURL,
    extraHTTPHeaders: { Authorization: `Bearer ${body.token}` },
  });
  return { api, token: body.token };
}

/** Lists this admin's organization as a marketplace operator with one active offer on a fabric node. */
async function publishOffer(api: APIRequestContext, title: string): Promise<void> {
  const operator = await api.post('/api/marketplace/operators', {
    data: { display_name: 'E2E Live Operator', description: 'Created by tests/e2e/live-stack.spec.ts' },
  });
  // 409: the operator profile survives from an earlier run against the same database.
  expect([201, 409], await operator.text()).toContain(operator.status());

  const nodesResponse = await api.get('/api/marketplace/nodes');
  expect(nodesResponse.status(), await nodesResponse.text()).toBe(200);
  const { nodes } = (await nodesResponse.json()) as { nodes: Array<{ node_id: string }> };
  expect(nodes.length, 'api-server reports no fabric node').toBeGreaterThan(0);
  const nodeID = nodes[0].node_id;

  const assign = await api.put(`/api/marketplace/nodes/${encodeURIComponent(nodeID)}`, {
    data: { operator_organization_id: adminOrgID },
  });
  expect(assign.status(), await assign.text()).toBe(200);

  const created = await api.post('/api/marketplace/offers', {
    data: {
      node_id: nodeID,
      title,
      description: 'KVM capacity listed by the live browser journey.',
      tags: ['e2e'],
      usd_per_vcpu_hour: 0.027,
      usd_per_gb_egress: 0.01,
      usd_per_migration: 0,
      max_vcpus: 2,
      max_memory_mb: 1024,
      max_disk_gb: 4,
    },
  });
  expect(created.status(), await created.text()).toBe(201);
  const offer = (await created.json()) as { id: string };

  const activated = await api.post(`/api/marketplace/offers/${offer.id}/status`, { data: { status: 'active' } });
  expect(activated.status(), await activated.text()).toBe(200);
}

function previousMonthLabel(now = new Date()): string {
  const start = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth() - 1, 1));
  return `${start.getUTCFullYear()}${String(start.getUTCMonth() + 1).padStart(2, '0')}`;
}

type BrowserWatch = {
  /** Console errors (other than the browser's own failed-request lines) and uncaught exceptions. */
  errors: string[];
  /** HTTP responses >= 400 (API and page assets), tagged with whether a user was signed in. */
  failedCalls: Array<{ signedIn: boolean; call: string }>;
  signedIn: boolean;
};

function watchBrowser(page: Page): BrowserWatch {
  const watch: BrowserWatch = { errors: [], failedCalls: [], signedIn: false };
  page.on('console', (message) => {
    // "Failed to load resource" duplicates a failed response, judged below with its URL.
    if (message.type() === 'error' && !message.text().startsWith('Failed to load resource')) {
      watch.errors.push(`console: ${message.text()}`);
    }
  });
  page.on('pageerror', (error) => watch.errors.push(`pageerror: ${error.message}`));
  page.on('response', (response) => {
    const url = new URL(response.url());
    if (response.status() >= 400) {
      watch.failedCalls.push({
        signedIn: watch.signedIn,
        call: `${response.request().method()} ${url.pathname} ${response.status()}`,
      });
    }
  });
  return watch;
}

// Without a session the app probes /api/auth/me (and /refresh when it still holds
// a token) on every load; those 401s are the expected answer, nothing else is.
const anonymousProbe = /^(GET \/api\/auth\/me|POST \/api\/auth\/refresh) 401$/;

test('seeded admin signs in, browses dashboard, VMs, billing and marketplace, and signs out', async ({ page }) => {
  const { api, token: setupToken } = await apiLogin();
  const offerTitle = `E2E live offer ${Date.now()}`;
  await publishOffer(api, offerTitle);
  // Setup used its own session; the browser below signs in on its own.
  await api.post('/api/auth/logout', { data: {} });
  await api.dispose();
  expect(setupToken).not.toBe('');

  const watch = watchBrowser(page);

  await test.step('sign in through the login form', async () => {
    await page.goto('/auth/login');
    await page.getByLabel('Email').fill(adminEmail);
    await page.getByLabel('Password').fill(adminPassword);
    watch.signedIn = true;
    await page.getByRole('button', { name: /^(Login|Sign in)$/i }).click();
    await expect(page).toHaveURL(/\/dashboard$/);
  });

  await test.step('dashboard', async () => {
    await expect(page.getByRole('heading', { name: 'Dashboard', exact: true })).toBeVisible();
    await expect(page.getByText('Live operational overview for the release-candidate surface.')).toBeVisible();
    await expect(page.getByRole('link', { name: /Marketplace/ })).toBeVisible();
  });

  await test.step('VM inventory from the live /api/v1/vms', async () => {
    const listed = page.waitForResponse((r) => new URL(r.url()).pathname === '/api/v1/vms' && r.request().method() === 'GET');
    await page.goto('/vms');
    const response = await listed;
    expect(response.status()).toBe(200);
    // GET /api/v1/vms is paged: {vms, limit, offset, has_more}.
    const body = (await response.json()) as { vms: unknown[]; limit: number; offset: number; has_more: boolean };
    expect(Array.isArray(body.vms)).toBe(true);
    expect(body.offset).toBe(0);
    expect(typeof body.has_more).toBe('boolean');
    await expect(page.getByRole('heading', { name: 'Virtual Machines', exact: true })).toBeVisible();
    await expect(page.getByText(body.has_more ? /\d+ shown, more available/ : /\d+ total/)).toBeVisible();
  });

  await test.step('billing usage cards and an invoice generated from seeded usage', async () => {
    await page.goto('/billing');
    await expect(page.getByRole('heading', { name: 'Billing', exact: true })).toBeVisible();
    for (const title of ['Total egress', 'Migrations', 'Job seconds', 'vCPU hours', 'Estimated cost (USD)']) {
      await expect(page.getByRole('heading', { name: title, exact: true })).toBeVisible();
    }
    await expect(page.getByRole('heading', { name: 'Invoices', exact: true })).toBeVisible();

    const generated = page.waitForResponse(
      (r) => new URL(r.url()).pathname === '/api/billing/invoices/generate' && r.request().method() === 'POST',
    );
    await page.getByRole('button', { name: 'Generate last month' }).click();
    expect((await generated).status()).toBe(200);
    await expect(page.getByRole('cell', { name: new RegExp(`^INV-${previousMonthLabel()}-[0-9A-F]{8}$`) })).toBeVisible();
  });

  await test.step('marketplace lists the live offer', async () => {
    await page.goto('/marketplace');
    await expect(page.getByRole('heading', { name: 'Marketplace' })).toBeVisible();
    await page.getByLabel('Search').fill(offerTitle);
    await expect(page.getByText(offerTitle)).toBeVisible();
    await expect(page.getByText('E2E Live Operator').first()).toBeVisible();
  });

  await test.step('sign out revokes the session', async () => {
    const browserToken = await page.evaluate(() => window.localStorage.getItem('novacron_token'));
    expect(browserToken).toBeTruthy();

    await page.goto('/dashboard');
    await expect(page.getByRole('heading', { name: 'Dashboard', exact: true })).toBeVisible();
    // The overview tile settles after its monitoring, network and user calls;
    // signing out earlier would race them against the revoked token.
    await expect(page.getByText(/memory in use$/)).toBeVisible();
    const loggedOut = page.waitForResponse(
      (r) => new URL(r.url()).pathname === '/api/auth/logout' && r.request().method() === 'POST',
    );
    await page.getByRole('button', { name: 'Sign out' }).click();
    expect((await loggedOut).status()).toBe(200);
    watch.signedIn = false;
    await expect(page).toHaveURL(/\/auth\/login$/);
    expect(await page.evaluate(() => window.localStorage.getItem('novacron_token'))).toBeNull();

    const probe = await playwrightRequest.newContext({ baseURL: apiURL });
    const me = await probe.get('/api/auth/me', { headers: { Authorization: `Bearer ${browserToken}` } });
    expect(me.status()).toBe(401);
    await probe.dispose();

    await page.goto('/dashboard');
    await expect(page).toHaveURL(/\/auth\/login$/);
  });

  expect(watch.errors).toEqual([]);
  expect(watch.failedCalls.filter((entry) => entry.signedIn).map((entry) => entry.call)).toEqual([]);
  const anonymousFailures = watch.failedCalls.filter((entry) => !entry.signedIn).map((entry) => entry.call);
  expect(anonymousFailures.filter((call) => !anonymousProbe.test(call))).toEqual([]);
});
