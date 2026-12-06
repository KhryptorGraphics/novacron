import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe, toHaveNoViolations } from 'jest-axe';

import BillingPage from '@/app/billing/page';

expect.extend(toHaveNoViolations);

jest.mock('@/components/auth/AuthGuard', () => ({
  __esModule: true,
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

// The page reads ?paid=1 to show the payment-confirmed banner.
const mockSearchParams = { get: (key: string) => (key === 'paid' ? '1' : null) };
jest.mock('next/navigation', () => ({
  useSearchParams: () => mockSearchParams,
}));

// The billing page asks the auth service for the caller's role (to gate the
// admin-only "Generate last month" control) and the bearer token. Mock it so
// the test controls both and does not depend on getCurrentUser's JWT-decode
// side effects (a non-JWT token would otherwise be dropped mid-test).
jest.mock('@/lib/auth', () => ({
  authService: {
    getToken: jest.fn(() => 'test-token'),
    getCurrentUser: jest.fn(() => ({ role: 'operator', roles: [] })),
  },
}));

// Radix Dialog renders through a portal and only mounts its content while
// open; inline it (honoring `open`) so assertions and axe see the dialog
// content in the document and nothing when it is closed.
jest.mock('@/components/ui/dialog', () => ({
  Dialog: ({ open, children }: { open?: boolean; children: React.ReactNode }) =>
    open ? <>{children}</> : null,
  DialogContent: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DialogHeader: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DialogTitle: ({ children }: { children: React.ReactNode }) => <h2>{children}</h2>,
  DialogDescription: ({ children }: { children: React.ReactNode }) => <p>{children}</p>,
}));

const summaryFixture = {
  org_id: '00000000-0000-0000-0000-000000000001',
  from: '2026-08-23T00:00:00Z',
  to: '2026-09-22T00:00:00Z',
  totals: {
    egress_bytes: 1610612736,
    egress_gb: 1.5,
    migrations: 4,
    job_seconds: 5400,
    vcpu_seconds: 7200,
    vcpu_hours: 2,
    estimated_cost_usd: 12.3456,
  },
  rate_card: {
    usd_per_gb_egress: 0.05,
    usd_per_vcpu_hour: 0.25,
    usd_per_job_second: 0.0005,
    usd_per_migration: 1.5,
  },
  note: 'measured consumption; rates are operator-configured via NOVACRON_RATE_* env (0 defaults mean unpriced, not free)',
};

const emptySummaryFixture = {
  ...summaryFixture,
  totals: {
    egress_bytes: 0,
    egress_gb: 0,
    migrations: 0,
    job_seconds: 0,
    vcpu_seconds: 0,
    vcpu_hours: 0,
    estimated_cost_usd: 0,
  },
  rate_card: {
    usd_per_gb_egress: 0,
    usd_per_vcpu_hour: 0,
    usd_per_job_second: 0,
    usd_per_migration: 0,
  },
};

function jsonResponse(payload: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => payload,
    text: async () => JSON.stringify(payload),
  } as Response;
}

// An open invoice and a paid one, mirroring the billing API's wire shape.
const invoiceFixture = {
  id: 'inv-1',
  number: 'INV-202610-ABCDEF01',
  organization_id: '00000000-0000-0000-0000-000000000001',
  period_start: '2026-09-01T00:00:00Z',
  period_end: '2026-10-01T00:00:00Z',
  currency: 'usd',
  total_cents: 1234,
  status: 'open',
  issued_at: '2026-10-01T00:00:00Z',
};

const paidInvoiceFixture = {
  ...invoiceFixture,
  id: 'inv-2',
  number: 'INV-202609-ZZZZZZZZ',
  period_start: '2026-08-01T00:00:00Z',
  period_end: '2026-09-01T00:00:00Z',
  total_cents: 5000,
  status: 'paid',
};

// Routes fetch by URL so the summary and invoice calls answer independently.
function routingFetch(summary: unknown, invoices: unknown) {
  return jest.fn(async (url: string) => {
    if (url.includes('/billing/usage/summary')) {
      return jsonResponse(summary);
    }
    if (url.includes('/billing/invoices')) {
      return jsonResponse({ invoices });
    }
    return jsonResponse({});
  }) as unknown as typeof fetch;
}

describe('BillingPage', () => {
  beforeEach(() => {
    window.localStorage.setItem('novacron_token', 'test-token');
  });

  afterEach(() => {
    window.localStorage.clear();
    jest.resetAllMocks();
  });

  it('renders the metered totals, window and configured rate card', async () => {
    const fetchMock = jest
      .fn()
      .mockResolvedValue(jsonResponse(summaryFixture)) as unknown as typeof fetch;
    global.fetch = fetchMock;

    render(<BillingPage />);

    expect(screen.getByText('Billing')).toBeInTheDocument();
    expect(screen.getByText(/Loading metered usage/)).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText('Total egress')).toBeInTheDocument();
    });

    expect(screen.getByText('1.5 GiB')).toBeInTheDocument();
    expect(screen.getByText(/1\.500 GiB billed/)).toBeInTheDocument();
    expect(screen.getByText('4')).toBeInTheDocument();
    expect(screen.getByText('5,400.0')).toBeInTheDocument();
    expect(screen.getByText('2.00')).toBeInTheDocument();
    expect(screen.getByText('$12.3456')).toBeInTheDocument();
    expect(screen.getByText('2026-08-23T00:00:00Z')).toBeInTheDocument();
    expect(screen.getByText('2026-09-22T00:00:00Z')).toBeInTheDocument();
    expect(screen.getByText('00000000-0000-0000-0000-000000000001')).toBeInTheDocument();

    // Rate card rows, including the unpriced-note for the configured rates.
    expect(screen.getByText('$0.05')).toBeInTheDocument();
    expect(screen.getByText('$0.25')).toBeInTheDocument();
    expect(screen.getByText('$0.0005')).toBeInTheDocument();
    expect(screen.getByText('$1.50')).toBeInTheDocument();
    expect(screen.queryByText(/No metered activity yet/)).not.toBeInTheDocument();

    expect(fetchMock).toHaveBeenCalledWith(
      'http://localhost:8090/api/billing/usage/summary',
      expect.objectContaining({
        headers: expect.objectContaining({ Authorization: 'Bearer test-token' }),
      }),
    );
  });

  it('renders the failure message when the summary request fails', async () => {
    global.fetch = jest
      .fn()
      .mockResolvedValue(jsonResponse({ error: 'usage summary query failed' }, 500)) as unknown as typeof fetch;

    render(<BillingPage />);

    await waitFor(() => {
      expect(screen.getByText('Billing usage load failed')).toBeInTheDocument();
    });

    expect(screen.getByText('Failed to load billing usage: usage summary query failed')).toBeInTheDocument();
    expect(screen.queryByText('Total egress')).not.toBeInTheDocument();
  });

  it('states the empty case explicitly when nothing was metered', async () => {
    global.fetch = jest
      .fn()
      .mockResolvedValue(jsonResponse(emptySummaryFixture)) as unknown as typeof fetch;

    render(<BillingPage />);

    await waitFor(() => {
      expect(
        screen.getByText('No metered activity yet; rates are operator-configured'),
      ).toBeInTheDocument();
    });

    expect(screen.getAllByText('$0.00').length).toBeGreaterThanOrEqual(5);
    expect(screen.queryByText('Billing usage load failed')).not.toBeInTheDocument();
  });

  it('has no detectable accessibility violations', async () => {
    const fetchMock = jest
      .fn()
      .mockResolvedValue(jsonResponse(summaryFixture)) as unknown as typeof fetch;
    global.fetch = fetchMock;

    const { container } = render(<BillingPage />);

    await waitFor(() => {
      expect(screen.getByText('Billing')).toBeInTheDocument();
    });

    expect(await axe(container)).toHaveNoViolations();
  });

  it('renders invoices with number, period, total and status', async () => {
    global.fetch = routingFetch(summaryFixture, [invoiceFixture, paidInvoiceFixture]);

    render(<BillingPage />);

    await waitFor(() => {
      expect(screen.getByText('INV-202610-ABCDEF01')).toBeInTheDocument();
    });

    expect(screen.getByText('$12.34')).toBeInTheDocument();
    expect(screen.getByText('2026-09-01 → 2026-10-01')).toBeInTheDocument();
    expect(screen.getByText('open')).toBeInTheDocument();
    expect(screen.getByText('paid')).toBeInTheDocument();
  });

  it('appends the next page of invoices with Load more until the server has no more', async () => {
    const urls: string[] = [];
    // One invoice per page, whatever the limit.
    global.fetch = jest.fn(async (url: string) => {
      if (url.includes('/billing/usage/summary')) return jsonResponse(summaryFixture);
      urls.push(url);
      const offset = Number(new URL(url).searchParams.get('offset') ?? 0);
      const all = [invoiceFixture, paidInvoiceFixture];
      return jsonResponse({ invoices: all.slice(offset, offset + 1), limit: 1, offset, has_more: offset + 1 < all.length });
    }) as unknown as typeof fetch;

    render(<BillingPage />);

    expect(await screen.findByText('INV-202610-ABCDEF01')).toBeInTheDocument();
    expect(screen.queryByText('INV-202609-ZZZZZZZZ')).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Load more invoices' }));

    expect(await screen.findByText('INV-202609-ZZZZZZZZ')).toBeInTheDocument();
    expect(screen.getByText('INV-202610-ABCDEF01')).toBeInTheDocument();
    expect(urls).toEqual([
      'http://localhost:8090/api/billing/invoices?limit=50&offset=0',
      'http://localhost:8090/api/billing/invoices?limit=50&offset=1',
    ]);
    expect(screen.queryByRole('button', { name: 'Load more invoices' })).not.toBeInTheDocument();
  });

  it('shows the payment-confirmed banner when ?paid=1 is present', async () => {
    global.fetch = routingFetch(summaryFixture, [invoiceFixture]);

    render(<BillingPage />);

    await waitFor(() => {
      expect(screen.getByText('Payment confirmed')).toBeInTheDocument();
    });
  });

  it('Pay follows the returned checkout URL', async () => {
    Object.defineProperty(window, 'location', {
      writable: true,
      value: { href: '' },
    });
    global.fetch = jest.fn(async (url: string) => {
      if (url.includes('/billing/usage/summary')) return jsonResponse(summaryFixture);
      if (url.includes('/pay')) return jsonResponse({ payment_url: 'https://checkout.stripe.com/pay/cs_test_9' });
      if (url.includes('/billing/invoices')) return jsonResponse({ invoices: [invoiceFixture] });
      return jsonResponse({});
    }) as unknown as typeof fetch;

    render(<BillingPage />);
    await screen.findByText('INV-202610-ABCDEF01');

    await userEvent.click(screen.getByRole('button', { name: 'Pay' }));

    await waitFor(() => {
      expect(window.location.href).toBe('https://checkout.stripe.com/pay/cs_test_9');
    });
  });

  it('shows the gateway message when Pay answers 503', async () => {
    global.fetch = jest.fn(async (url: string) => {
      if (url.includes('/billing/usage/summary')) return jsonResponse(summaryFixture);
      if (url.includes('/pay')) return jsonResponse({ error: 'payment gateway not configured' }, 503);
      if (url.includes('/billing/invoices')) return jsonResponse({ invoices: [invoiceFixture] });
      return jsonResponse({});
    }) as unknown as typeof fetch;

    render(<BillingPage />);
    await screen.findByText('INV-202610-ABCDEF01');

    await userEvent.click(screen.getByRole('button', { name: 'Pay' }));

    await waitFor(() => {
      expect(screen.getByText('payment gateway not configured')).toBeInTheDocument();
    });
  });
});