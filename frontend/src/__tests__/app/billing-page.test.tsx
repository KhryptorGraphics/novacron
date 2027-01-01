import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe, toHaveNoViolations } from 'jest-axe';

import BillingPage from '@/app/billing/page';

expect.extend(toHaveNoViolations);

jest.mock('@/components/auth/AuthGuard', () => ({
  __esModule: true,
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

// The query string Stripe redirects back with (?invoice=<id>&paid=1).
let mockQuery: Record<string, string> = {};
jest.mock('next/navigation', () => ({
  useSearchParams: () => ({ get: (key: string) => mockQuery[key] ?? null }),
}));

// The billing page asks the auth service for the caller's role (to gate the
// admin-only invoice controls) and the bearer token. Plain functions keep the
// mock working after afterEach's resetAllMocks; mockRole selects the role.
let mockRole = 'operator';
jest.mock('@/lib/auth', () => ({
  authService: {
    getToken: () => 'test-token',
    getCurrentUser: () => ({ role: mockRole, roles: [] }),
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
    mockRole = 'operator';
    mockQuery = {};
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

  // Answers the invoice lookup the redirect notice makes with `lookup`.
  function fetchForReturn(lookup: () => Response) {
    return jest.fn(async (url: string) => {
      if (url.includes('/billing/usage/summary')) return jsonResponse(summaryFixture);
      if (url.endsWith('/billing/invoices/inv-1')) return lookup();
      if (url.includes('/billing/invoices')) return jsonResponse({ invoices: [invoiceFixture] });
      return jsonResponse({});
    }) as unknown as typeof fetch;
  }

  it('confirms a returned payment once the invoice is paid', async () => {
    mockQuery = { invoice: 'inv-1', paid: '1' };
    global.fetch = fetchForReturn(() => jsonResponse({ ...invoiceFixture, status: 'paid' }));

    render(<BillingPage />);

    expect(await screen.findByText('Payment confirmed')).toBeInTheDocument();
    expect(screen.queryByText('Payment processing')).not.toBeInTheDocument();
  });

  it('reports processing, not confirmed, when ?paid=1 names an unpaid invoice', async () => {
    mockQuery = { invoice: 'inv-1', paid: '1' };
    global.fetch = fetchForReturn(() => jsonResponse(invoiceFixture));

    render(<BillingPage />);

    expect(await screen.findByText(/INV-202610-ABCDEF01 is not confirmed yet/)).toBeInTheDocument();
    expect(screen.getByText('Payment processing')).toBeInTheDocument();
    expect(screen.queryByText('Payment confirmed')).not.toBeInTheDocument();
  });

  it('does not confirm a payment when the invoice cannot be read', async () => {
    mockQuery = { invoice: 'inv-1', paid: '1' };
    global.fetch = fetchForReturn(() => jsonResponse({ error: 'invoice not found' }, 404));

    render(<BillingPage />);

    expect(await screen.findByText(/could not be read: invoice not found/)).toBeInTheDocument();
    expect(screen.queryByText('Payment confirmed')).not.toBeInTheDocument();
  });

  it('shows no payment notice after a cancelled checkout', async () => {
    mockQuery = { invoice: 'inv-1' };
    const fetchMock = fetchForReturn(() => jsonResponse(invoiceFixture));
    global.fetch = fetchMock;

    render(<BillingPage />);
    await screen.findByText('INV-202610-ABCDEF01');

    expect(screen.queryByText(/Payment (processing|confirmed)/)).not.toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalledWith(
      'http://localhost:8090/api/billing/invoices/inv-1',
      expect.anything(),
    );
  });

  it('shows sub-cent unit prices instead of rounding them to $0.00', async () => {
    const line = { kind: 'job', quantity: 5000, unit: 'job second', amount_cents: 500 };
    global.fetch = jest.fn(async (url: string) => {
      if (url.includes('/billing/usage/summary')) return jsonResponse(summaryFixture);
      if (url.endsWith('/billing/invoices/inv-1')) {
        return jsonResponse({
          ...invoiceFixture,
          lines: [
            { ...line, description: 'Fabric jobs', unit_price_usd: 0.001 },
            { ...line, description: 'Tiny meter', unit_price_usd: 0.00002 },
          ],
        });
      }
      if (url.includes('/billing/invoices')) return jsonResponse({ invoices: [invoiceFixture] });
      return jsonResponse({});
    }) as unknown as typeof fetch;

    render(<BillingPage />);
    await userEvent.click(await screen.findByRole('button', { name: 'View' }));

    expect(await screen.findByText('$0.001')).toBeInTheDocument();
    expect(screen.getByText('$0.00002')).toBeInTheDocument();
  });

  it('Pay follows the returned checkout URL', async () => {
    // jsdom's window.location cannot be redefined and it only navigates within
    // the document, so the checkout URL is a fragment of the current one.
    const checkoutUrl = new URL('#checkout-cs_test_9', window.location.href).href;
    global.fetch = jest.fn(async (url: string) => {
      if (url.includes('/billing/usage/summary')) return jsonResponse(summaryFixture);
      if (url.includes('/pay')) return jsonResponse({ payment_url: checkoutUrl });
      if (url.includes('/billing/invoices')) return jsonResponse({ invoices: [invoiceFixture] });
      return jsonResponse({});
    }) as unknown as typeof fetch;

    render(<BillingPage />);
    await screen.findByText('INV-202610-ABCDEF01');

    await userEvent.click(screen.getByRole('button', { name: 'Pay' }));

    await waitFor(() => {
      expect(window.location.href).toBe(checkoutUrl);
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

  it('hides the admin invoice actions from non-admins', async () => {
    global.fetch = routingFetch(summaryFixture, [invoiceFixture]);

    render(<BillingPage />);
    await screen.findByText('INV-202610-ABCDEF01');

    expect(screen.queryByRole('button', { name: 'Mark paid' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Void' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Collect peer usage' })).not.toBeInTheDocument();
  });

  it('requires a reference before marking an invoice paid, then posts it', async () => {
    mockRole = 'admin';
    type Call = { url: string; method: string; body: unknown };
    const calls: Call[] = [];
    global.fetch = jest.fn(async (url: string, init: RequestInit = {}) => {
      const method = init.method ?? 'GET';
      calls.push({ url, method, body: init.body ? JSON.parse(String(init.body)) : undefined });
      if (url.includes('/billing/usage/summary')) return jsonResponse(summaryFixture);
      if (url.includes('/mark-paid')) return jsonResponse({ ...invoiceFixture, status: 'paid' });
      if (url.includes('/billing/invoices')) return jsonResponse({ invoices: [invoiceFixture] });
      return jsonResponse({});
    }) as unknown as typeof fetch;

    render(<BillingPage />);
    await userEvent.click(await screen.findByRole('button', { name: 'Mark paid' }));

    // Confirm with no reference: refused locally, nothing posted.
    await userEvent.click(screen.getByRole('button', { name: 'Confirm payment' }));
    expect(screen.getByText('Enter the payment reference the operator recorded.')).toBeInTheDocument();
    expect(calls.filter((c) => c.url.includes('/mark-paid'))).toEqual([]);

    await userEvent.type(screen.getByLabelText('Payment reference'), 'wire-2026-11');
    await userEvent.click(screen.getByRole('button', { name: 'Confirm payment' }));

    await waitFor(() => {
      expect(screen.queryByRole('heading', { name: 'Mark invoice paid' })).not.toBeInTheDocument();
    });
    expect(calls).toContainEqual({
      url: 'http://localhost:8090/api/billing/invoices/inv-1/mark-paid',
      method: 'POST',
      body: { reference: 'wire-2026-11' },
    });
  });

  it('surfaces a 409 from mark-paid and refreshes the invoice list', async () => {
    mockRole = 'admin';
    let invoiceListCalls = 0;
    global.fetch = jest.fn(async (url: string, init: RequestInit = {}) => {
      const method = init.method ?? 'GET';
      if (url.includes('/billing/usage/summary')) return jsonResponse(summaryFixture);
      if (url.includes('/mark-paid') && method === 'POST') {
        return jsonResponse({ error: 'invoice is not open' }, 409);
      }
      if (url.includes('/billing/invoices')) {
        invoiceListCalls += 1;
        return jsonResponse({ invoices: [invoiceFixture] });
      }
      return jsonResponse({});
    }) as unknown as typeof fetch;

    render(<BillingPage />);
    await userEvent.click(await screen.findByRole('button', { name: 'Mark paid' }));
    await userEvent.type(screen.getByLabelText('Payment reference'), 'wire-1');
    await userEvent.click(screen.getByRole('button', { name: 'Confirm payment' }));

    expect(await screen.findByText('invoice is not open')).toBeInTheDocument();
    // The dialog stays open with the error, and the list was reloaded.
    expect(screen.getByRole('heading', { name: 'Mark invoice paid' })).toBeInTheDocument();
    await waitFor(() => expect(invoiceListCalls).toBeGreaterThanOrEqual(2));
  });

  it('voids an invoice only after confirmation', async () => {
    mockRole = 'admin';
    type Call = { url: string; method: string; body: unknown };
    const calls: Call[] = [];
    global.fetch = jest.fn(async (url: string, init: RequestInit = {}) => {
      const method = init.method ?? 'GET';
      calls.push({ url, method, body: init.body ? JSON.parse(String(init.body)) : undefined });
      if (url.includes('/billing/usage/summary')) return jsonResponse(summaryFixture);
      if (url.includes('/void')) return jsonResponse({ ...invoiceFixture, status: 'void' });
      if (url.includes('/billing/invoices')) return jsonResponse({ invoices: [invoiceFixture] });
      return jsonResponse({});
    }) as unknown as typeof fetch;

    render(<BillingPage />);
    await userEvent.click(await screen.findByRole('button', { name: 'Void' }));

    expect(screen.getByRole('heading', { name: 'Void INV-202610-ABCDEF01?' })).toBeInTheDocument();
    expect(calls.filter((c) => c.url.includes('/void'))).toEqual([]);

    await userEvent.click(screen.getByRole('button', { name: 'Void invoice' }));

    await waitFor(() => {
      expect(screen.queryByRole('heading', { name: 'Void INV-202610-ABCDEF01?' })).not.toBeInTheDocument();
    });
    expect(calls).toContainEqual({
      url: 'http://localhost:8090/api/billing/invoices/inv-1/void',
      method: 'POST',
      body: undefined,
    });
  });

  it('renders raw usage events and the per-peer collection result', async () => {
    mockRole = 'admin';
    const events = [
      {
        organization_id: '00000000-0000-0000-0000-000000000001',
        event_type: 'vcpu_seconds',
        vm_id: 'vm-1',
        quantity: 120,
        unit: 'vcpu_seconds',
        occurred_at: '2026-11-01T10:00:00Z',
      },
    ];
    global.fetch = jest.fn(async (url: string, init: RequestInit = {}) => {
      const method = init.method ?? 'GET';
      if (url.includes('/billing/usage/summary')) return jsonResponse(summaryFixture);
      if (url.includes('/billing/usage/collect') && method === 'POST') {
        return jsonResponse({
          'fab-b': {
            imported: 3,
            skipped: 1,
            rejected: ['event 7: unknown event type "made_up"'],
          },
          'fab-c': { imported: 0, error: 'forbidden' },
        });
      }
      if (url.includes('/billing/usage?')) {
        return jsonResponse({ events, limit: 100, offset: 0, has_more: false });
      }
      if (url.includes('/billing/invoices')) return jsonResponse({ invoices: [] });
      return jsonResponse({});
    }) as unknown as typeof fetch;

    render(<BillingPage />);
    await screen.findByText('Invoices');

    await userEvent.click(screen.getByRole('button', { name: 'Show events' }));

    // The event type and the unit are both rendered, so two matches exist.
    expect(await screen.findAllByText('vcpu_seconds')).toHaveLength(2);
    expect(screen.getByText('120.00')).toBeInTheDocument();
    expect(screen.getByText('vm-1')).toBeInTheDocument();
    expect(screen.getByText('2026-11-01 10:00:00')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Collect peer usage' }));

    expect(await screen.findByText('fab-b')).toBeInTheDocument();
    expect(screen.getByText('fab-c')).toBeInTheDocument();
    expect(screen.getByText('3')).toBeInTheDocument();
    expect(screen.getByText(/unknown event type "made_up"/)).toBeInTheDocument();
    expect(screen.getByText('forbidden')).toBeInTheDocument();
  });
});