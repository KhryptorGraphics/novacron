import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { axe, toHaveNoViolations } from 'jest-axe';

import MarketplaceSellPage from '@/app/marketplace/sell/page';

expect.extend(toHaveNoViolations);

jest.mock('@/components/auth/AuthGuard', () => ({
  __esModule: true,
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

jest.mock('next/navigation', () => ({
  useRouter: () => ({ replace: jest.fn(), push: jest.fn() }),
  usePathname: () => '/marketplace/sell',
}));

let mockRole = 'operator';

jest.mock('@/lib/auth', () => ({
  authService: {
    getToken: () => 'test-token',
    getCurrentUser: () => ({ role: mockRole, roles: [] }),
  },
}));

jest.mock('@/components/ui/dialog', () => ({
  Dialog: ({ open, children }: { open?: boolean; children: React.ReactNode }) => (open ? <>{children}</> : null),
  // Radix names the dialog by its title; the mock does the same.
  DialogContent: ({ children }: { children: React.ReactNode }) => (
    <div role="dialog" aria-labelledby="mock-dialog-title">
      {children}
    </div>
  ),
  DialogHeader: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DialogFooter: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DialogTitle: ({ children }: { children: React.ReactNode }) => <h2 id="mock-dialog-title">{children}</h2>,
  DialogDescription: ({ children }: { children: React.ReactNode }) => <p>{children}</p>,
}));

function jsonResponse(payload: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => payload,
    text: async () => JSON.stringify(payload),
  } as Response;
}

const profile = {
  organization_id: 'org-1',
  display_name: 'Acme Compute',
  description: 'Racks in Frankfurt',
  contact_email: 'ops@example.com',
  stripe_account_id: '',
  status: 'active',
  created_at: '2026-11-01T00:00:00Z',
  updated_at: '2026-11-01T00:00:00Z',
};

const offer = {
  id: 'offer-1',
  operator_organization_id: 'org-1',
  operator_name: 'Acme Compute',
  node_id: 'fab-a',
  title: 'GPU box',
  description: '',
  tags: ['gpu'],
  usd_per_vcpu_hour: 0.027,
  usd_per_gb_egress: 0.05,
  usd_per_migration: 0.5,
  max_vcpus: 8,
  max_memory_mb: 16384,
  max_disk_gb: 200,
  status: 'active',
  created_at: '2026-11-01T00:00:00Z',
  updated_at: '2026-11-01T00:00:00Z',
  node: {
    arch: 'amd64',
    cores: 16,
    mem_total_mb: 65536,
    mem_available_mb: 32768,
    storage_free_gb: 500,
    reachable: true,
    drain_state: 'draining',
  },
  link: null,
  rating_avg: 0,
  rating_count: 0,
};

const earnings = {
  pending_cents: 1250,
  accrued_cents: 880,
  paid_cents: 10000,
  by_offer: [{ offer_id: 'offer-1', title: 'GPU box', gross_cents: 1000, net_cents: 880, orders: 3 }],
  monthly: [
    { month: '2026-10', gross_cents: 500, net_cents: 440 },
    { month: '2026-11', gross_cents: 1000, net_cents: 880 },
  ],
};

const payout = {
  id: 'payout-1',
  operator_organization_id: 'org-1',
  operator_name: 'Acme Compute',
  gross_cents: 1000,
  fee_cents: 120,
  net_cents: 880,
  status: 'accrued',
  payment_provider: '',
  payment_reference: '',
  created_at: '2026-11-02T00:00:00Z',
  paid_at: null,
};

type Call = { url: string; method: string; body: unknown };

function sellFetch(calls: Call[], registered: boolean) {
  return jest.fn(async (url: string, init: RequestInit = {}) => {
    const method = init.method ?? 'GET';
    calls.push({ url, method, body: init.body ? JSON.parse(String(init.body)) : undefined });
    if (url.endsWith('/operators') && method === 'POST') return jsonResponse(profile, 201);
    if (url.endsWith('/operators/me')) {
      return registered ? jsonResponse(profile) : jsonResponse({ error: 'operator not registered' }, 404);
    }
    if (url.includes('/offers?')) return jsonResponse({ offers: [offer] });
    if (url.endsWith('/offers/offer-1/status')) return jsonResponse({ ...offer, status: 'paused' });
    if (url.endsWith('/earnings')) return jsonResponse(earnings);
    if (url.includes('/payouts?')) return jsonResponse({ payouts: [payout], limit: 50, offset: 0, has_more: false });
    if (url.endsWith('/nodes')) {
      return jsonResponse({
        nodes: [
          {
            node_id: 'fab-a',
            arch: 'amd64',
            cores: 16,
            mem_total_mb: 32768,
            mem_available_mb: 16384,
            storage_free_gb: 500,
            reachable: true,
            operator_organization_id: 'org-1',
            operator_name: 'Acme Compute',
          },
        ],
      });
    }
    return jsonResponse({});
  }) as unknown as typeof fetch;
}

function renderPage() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <MarketplaceSellPage />
    </QueryClientProvider>,
  );
}

describe('MarketplaceSellPage', () => {
  beforeEach(() => {
    mockRole = 'operator';
  });

  it('tells a viewer that selling needs the operator role, without asking the server', async () => {
    mockRole = 'viewer';
    const calls: Call[] = [];
    global.fetch = sellFetch(calls, false);

    const { container } = renderPage();

    expect(screen.getByText('Selling needs the operator role')).toBeInTheDocument();
    expect(screen.queryByText(/could not be loaded/i)).not.toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Browse the marketplace' })).toHaveAttribute('href', '/marketplace');
    expect(calls).toEqual([]);
    expect(await axe(container)).toHaveNoViolations();
  });

  it('offers the registration form when the profile request answers 404', async () => {
    const calls: Call[] = [];
    global.fetch = sellFetch(calls, false);

    renderPage();

    expect(await screen.findByRole('heading', { name: 'Sell capacity' })).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'Register as operator' }));
    expect(screen.getByText('Display name must be 3 to 80 characters.')).toBeInTheDocument();

    await userEvent.type(screen.getByLabelText('Display name'), 'Acme Compute');
    await userEvent.type(screen.getByLabelText('Contact email'), 'ops@example.com');
    await userEvent.click(screen.getByRole('button', { name: 'Register as operator' }));

    await waitFor(() =>
      expect(calls).toContainEqual({
        url: 'http://localhost:8090/api/marketplace/operators',
        method: 'POST',
        body: { display_name: 'Acme Compute', description: '', contact_email: 'ops@example.com', stripe_account_id: '' },
      }),
    );
  });

  it('shows earnings, the offers table and payouts for a registered operator', async () => {
    const calls: Call[] = [];
    global.fetch = sellFetch(calls, true);

    renderPage();

    expect(await screen.findByRole('heading', { name: 'Acme Compute' })).toBeInTheDocument();
    expect(await screen.findByRole('link', { name: 'GPU box' })).toBeInTheDocument();
    expect(await screen.findByText('$12.50')).toBeInTheDocument();
    expect(screen.getByText('$100.00')).toBeInTheDocument();
    expect(screen.getAllByText('$8.80').length).toBeGreaterThanOrEqual(2);
    expect(screen.getByRole('cell', { name: '$1.20' })).toBeInTheDocument();
    // Browse leaves this offer out while its node drains: say why.
    expect(screen.getByText('Node in maintenance: not listed')).toBeInTheDocument();

    const listed = screen.getByRole('switch', { name: 'List GPU box' });
    expect(listed).toBeChecked();
    await userEvent.click(listed);

    await waitFor(() =>
      expect(calls).toContainEqual({
        url: 'http://localhost:8090/api/marketplace/offers/offer-1/status',
        method: 'POST',
        body: { status: 'paused' },
      }),
    );
  });

  it('has no detectable accessibility violations on the registration form', async () => {
    global.fetch = sellFetch([], false);
    const { container } = renderPage();
    await screen.findByRole('heading', { name: 'Sell capacity' });
    expect(await axe(container)).toHaveNoViolations();
  });

  it('has no detectable accessibility violations on the operator dashboard', async () => {
    global.fetch = sellFetch([], true);
    const { container } = renderPage();
    await screen.findByRole('link', { name: 'GPU box' });
    await screen.findByText('$12.50');
    expect(await axe(container)).toHaveNoViolations();
  });
});
