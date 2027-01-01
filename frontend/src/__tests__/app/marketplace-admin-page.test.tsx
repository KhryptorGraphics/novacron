import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { axe, toHaveNoViolations } from 'jest-axe';
import type * as ReactModule from 'react';
import type { ReactElement, ReactNode } from 'react';

import AdminMarketplacePage from '@/app/admin/marketplace/page';

expect.extend(toHaveNoViolations);

jest.mock('@/lib/auth', () => ({
  authService: {
    getToken: () => 'test-token',
    getCurrentUser: () => ({ role: 'admin', roles: ['admin'] }),
  },
}));

jest.mock('@/components/ui/dialog', () => ({
  Dialog: ({ open, children }: { open?: boolean; children: ReactNode }) => (open ? <>{children}</> : null),
  // Radix names the dialog by its title; the mock does the same.
  DialogContent: ({ children }: { children: ReactNode }) => (
    <div role="dialog" aria-labelledby="mock-dialog-title">
      {children}
    </div>
  ),
  DialogHeader: ({ children }: { children: ReactNode }) => <>{children}</>,
  DialogFooter: ({ children }: { children: ReactNode }) => <>{children}</>,
  DialogTitle: ({ children }: { children: ReactNode }) => <h2 id="mock-dialog-title">{children}</h2>,
  DialogDescription: ({ children }: { children: ReactNode }) => <p>{children}</p>,
}));

// Radix Select cannot be opened in jsdom; render it as a native select with
// the trigger's accessible name and the items as options.
jest.mock('@/components/ui/select', () => {
  const { Children, isValidElement } = jest.requireActual<typeof ReactModule>('react');
  function SelectTrigger(_props: { 'aria-label'?: string; children?: ReactNode }) {
    return null;
  }
  function SelectValue() {
    return null;
  }
  function SelectContent({ children }: { children: ReactNode }) {
    return <>{children}</>;
  }
  function SelectItem({ value, children }: { value: string; children: ReactNode }) {
    return <option value={value}>{children}</option>;
  }
  function Select({
    value,
    onValueChange,
    disabled,
    children,
  }: {
    value?: string;
    onValueChange?: (value: string) => void;
    disabled?: boolean;
    children: ReactNode;
  }) {
    let label: string | undefined;
    const options: ReactNode[] = [];
    Children.forEach(children, (child) => {
      if (!isValidElement(child)) return;
      const element = child as ReactElement<{ 'aria-label'?: string; children?: ReactNode }>;
      if (element.type === SelectTrigger) label = element.props['aria-label'];
      if (element.type === SelectContent) options.push(element.props.children);
    });
    return (
      <select aria-label={label} value={value} disabled={disabled} onChange={(e) => onValueChange?.(e.target.value)}>
        {options}
      </select>
    );
  }
  return { Select, SelectTrigger, SelectValue, SelectContent, SelectItem };
});

function jsonResponse(payload: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => payload,
    text: async () => JSON.stringify(payload),
  } as Response;
}

const operators = [
  {
    organization_id: 'org-1',
    display_name: 'Acme Compute',
    description: '',
    contact_email: 'ops@example.com',
    stripe_account_id: '',
    status: 'active',
    created_at: '2026-11-01T00:00:00Z',
    updated_at: '2026-11-01T00:00:00Z',
  },
];

const nodes = [
  {
    node_id: 'fab-a',
    arch: 'amd64',
    cores: 16,
    mem_total_mb: 32768,
    mem_available_mb: 16384,
    storage_free_gb: 500,
    reachable: true,
    operator_organization_id: null,
    operator_name: null,
  },
];

const stats = {
  gmv_cents: 123456,
  fee_cents: 14815,
  operators: 1,
  active_offers: 3,
  orders: { provisioning: 0, active: 2, completed: 5, cancelled: 1, failed: 0 },
};

const payouts = [
  {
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
  },
];

type Call = { url: string; method: string; body: unknown };

function adminFetch(calls: Call[]) {
  return jest.fn(async (url: string, init: RequestInit = {}) => {
    const method = init.method ?? 'GET';
    calls.push({ url, method, body: init.body ? JSON.parse(String(init.body)) : undefined });
    if (url.endsWith('/admin/stats')) return jsonResponse(stats);
    if (url.includes('/marketplace/operators?')) return jsonResponse({ operators, offset: 0, has_more: false });
    if (url.endsWith('/marketplace/nodes')) return jsonResponse({ nodes });
    if (url.endsWith('/nodes/fab-a')) return jsonResponse({ node_id: 'fab-a', operator_organization_id: 'org-1' });
    if (url.includes('/marketplace/payouts?')) return jsonResponse({ payouts, offset: 0, has_more: false });
    if (url.endsWith('/payouts/payout-1/pay')) return jsonResponse({ ...payouts[0], status: 'paid' });
    return jsonResponse({});
  }) as unknown as typeof fetch;
}

function renderPage() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <AdminMarketplacePage />
    </QueryClientProvider>,
  );
}

describe('AdminMarketplacePage', () => {
  it('shows platform statistics', async () => {
    global.fetch = adminFetch([]);

    renderPage();

    expect(await screen.findByText('$1,234.56')).toBeInTheDocument();
    expect(screen.getByText('$148.15')).toBeInTheDocument();
  });

  it('assigns a node to an operator', async () => {
    const calls: Call[] = [];
    global.fetch = adminFetch(calls);

    renderPage();
    const select = await screen.findByRole('combobox', { name: 'Operator for fab-a' });
    await screen.findByRole('option', { name: 'Acme Compute' });
    await userEvent.selectOptions(select, 'org-1');

    await waitFor(() =>
      expect(calls).toContainEqual({
        url: 'http://localhost:8090/api/marketplace/nodes/fab-a',
        method: 'PUT',
        body: { operator_organization_id: 'org-1' },
      }),
    );
  });

  it('requires a reference to pay an operator without a Stripe account', async () => {
    const calls: Call[] = [];
    global.fetch = adminFetch(calls);

    renderPage();
    await userEvent.click(await screen.findByRole('button', { name: 'Pay' }));
    await userEvent.click(screen.getByRole('button', { name: 'Mark paid' }));
    expect(screen.getByText('Enter the reference of the manual payment.')).toBeInTheDocument();

    await userEvent.type(screen.getByLabelText('Payment reference'), 'SEPA-42');
    await userEvent.click(screen.getByRole('button', { name: 'Mark paid' }));

    await waitFor(() =>
      expect(calls).toContainEqual({
        url: 'http://localhost:8090/api/marketplace/payouts/payout-1/pay',
        method: 'POST',
        body: { reference: 'SEPA-42' },
      }),
    );
  });

  it('shows a payout left paying by a Stripe failure with a Retry that resumes it', async () => {
    const calls: Call[] = [];
    const base = adminFetch(calls);
    let status = 'accrued';
    let transfers = 0;
    global.fetch = jest.fn(async (url: string, init: RequestInit = {}) => {
      if (url.includes('/marketplace/payouts?')) {
        return jsonResponse({ payouts: [{ ...payouts[0], status }], offset: 0, has_more: false });
      }
      if (url.endsWith('/payouts/payout-1/pay')) {
        calls.push({ url, method: 'POST', body: JSON.parse(String(init.body)) });
        transfers += 1;
        if (transfers === 1) {
          status = 'paying';
          return jsonResponse({ error: 'stripe transfer failed; the payout stays paying and a retry resumes it' }, 502);
        }
        status = 'paid';
        return jsonResponse({ ...payouts[0], status });
      }
      return base(url, init);
    }) as unknown as typeof fetch;

    renderPage();
    await userEvent.click(await screen.findByRole('button', { name: 'Pay' }));
    await userEvent.type(screen.getByLabelText('Payment reference'), 'unused');
    await userEvent.click(screen.getByRole('button', { name: 'Mark paid' }));

    expect(await screen.findByText(/stays paying/)).toBeInTheDocument();
    await userEvent.click(await screen.findByRole('button', { name: 'Retry' }));

    await waitFor(() => expect(screen.queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument());
    expect(screen.getByText('paid')).toBeInTheDocument();
    expect(calls.filter((c) => c.url.endsWith('/pay')).map((c) => c.body)).toEqual([{ reference: 'unused' }, {}]);
  });

  it('pages the operators table with Load more while node pickers read every operator', async () => {
    const second = { ...operators[0], organization_id: 'org-2', display_name: 'Beta Racks' };
    const all = [operators[0], second];
    const calls: Call[] = [];
    const base = adminFetch(calls);
    global.fetch = jest.fn(async (url: string, init: RequestInit = {}) => {
      if (url.includes('/marketplace/operators?')) {
        calls.push({ url, method: 'GET', body: undefined });
        const params = new URL(url).searchParams;
        const offset = Number(params.get('offset'));
        // The table asks for 50 a page; the fake serves one. The picker asks for 500 and gets all.
        const size = params.get('limit') === '500' ? all.length : 1;
        return jsonResponse({ operators: all.slice(offset, offset + size), offset, has_more: offset + size < all.length });
      }
      return base(url, init);
    }) as unknown as typeof fetch;

    renderPage();

    expect(await screen.findByRole('switch', { name: 'Acme Compute active' })).toBeInTheDocument();
    expect(screen.queryByRole('switch', { name: 'Beta Racks active' })).not.toBeInTheDocument();
    // The node picker already lists both operators from its own full read.
    await screen.findByRole('option', { name: 'Beta Racks' });

    await userEvent.click(screen.getByRole('button', { name: 'Load more operators' }));

    expect(await screen.findByRole('switch', { name: 'Beta Racks active' })).toBeInTheDocument();
    expect(calls.map((c) => c.url).filter((u) => u.includes('/operators?'))).toEqual(
      expect.arrayContaining([
        'http://localhost:8090/api/marketplace/operators?limit=50&offset=0',
        'http://localhost:8090/api/marketplace/operators?limit=50&offset=1',
        'http://localhost:8090/api/marketplace/operators?limit=500&offset=0',
      ]),
    );
    expect(screen.queryByRole('button', { name: 'Load more operators' })).not.toBeInTheDocument();
  });

  it('has no detectable accessibility violations', async () => {
    global.fetch = adminFetch([]);

    const { container } = renderPage();
    await screen.findByText('$1,234.56');
    await screen.findByRole('switch', { name: 'Acme Compute active' });
    await screen.findByRole('button', { name: 'Pay' });

    expect(await axe(container)).toHaveNoViolations();
  });
});
