import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { axe, toHaveNoViolations } from 'jest-axe';

import MarketplaceOrdersPage from '@/app/marketplace/orders/page';
import { defaultQueryRetry } from '@/providers/query-provider';

type QueryRetry = false | ((failureCount: number, error: unknown) => boolean);

expect.extend(toHaveNoViolations);

jest.mock('@/components/auth/AuthGuard', () => ({
  __esModule: true,
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

jest.mock('next/navigation', () => ({
  useRouter: () => ({ replace: jest.fn(), push: jest.fn() }),
  usePathname: () => '/marketplace/orders',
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

const baseOrder = {
  offer_id: 'offer-1',
  offer_title: 'GPU box',
  node_id: 'fab-a',
  buyer_organization_id: 'org-buyer',
  vcpus: 2,
  memory_mb: 1024,
  disk_gb: 10,
  image: '',
  usd_per_vcpu_hour: 0.027,
  usd_per_gb_egress: 0.05,
  usd_per_migration: 0.5,
  take_rate: 0.12,
  error: '',
  created_at: '2026-11-01T10:00:00Z',
};

const activeOrder = {
  ...baseOrder,
  id: 'order-active',
  name: 'web-1',
  vm_id: 'vm-1',
  status: 'active',
  reviewed: false,
  started_at: '2026-11-01T10:01:00Z',
  ended_at: null,
  vm_state: 'running',
};

const endedOrder = {
  ...baseOrder,
  id: 'order-ended',
  name: 'batch-7',
  vm_id: 'vm-7',
  status: 'completed',
  reviewed: false,
  started_at: '2026-10-01T10:01:00Z',
  ended_at: '2026-10-02T10:01:00Z',
  vm_state: 'unknown',
};

type Call = { url: string; method: string; body: unknown };

// ordersFetch serves the orders page's routes and records every call.
function ordersFetch(calls: Call[], options: { cancelStatus?: number } = {}) {
  return jest.fn(async (url: string, init: RequestInit = {}) => {
    const method = init.method ?? 'GET';
    calls.push({ url, method, body: init.body ? JSON.parse(String(init.body)) : undefined });
    if (url.endsWith('/operators/me')) return jsonResponse({ error: 'operator not registered' }, 404);
    if (url.includes('/orders?role=buyer')) return jsonResponse({ orders: [activeOrder, endedOrder] });
    if (url.endsWith('/order-active/cancel')) {
      return options.cancelStatus
        ? jsonResponse({ error: 'order is not active' }, options.cancelStatus)
        : jsonResponse({ ...activeOrder, status: 'cancelled' });
    }
    if (url.endsWith('/order-ended/review')) return jsonResponse({ ok: true }, 201);
    if (url.endsWith('/orders/order-active')) return jsonResponse({ ...activeOrder, vm_state_stale: false });
    return jsonResponse({});
  }) as unknown as typeof fetch;
}

function renderPage(retry: QueryRetry = false) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry, retryDelay: 0 } },
  });
  return {
    client,
    ...render(
      <QueryClientProvider client={client}>
        <MarketplaceOrdersPage />
      </QueryClientProvider>,
    ),
  };
}

describe('MarketplaceOrdersPage', () => {
  beforeEach(() => {
    mockRole = 'operator';
  });

  it('lists a viewer\'s purchases without asking for the operator profile', async () => {
    mockRole = 'viewer';
    const calls: Call[] = [];
    global.fetch = ordersFetch(calls);

    renderPage();

    expect(await screen.findByText('web-1')).toBeInTheDocument();
    expect(calls.filter((c) => c.url.includes('/operators'))).toEqual([]);
    expect(screen.queryByRole('tab', { name: 'Sales' })).not.toBeInTheDocument();
  });

  it('asks for the operator profile once when the server refuses it, even with retries on', async () => {
    const calls: Call[] = [];
    const inner = ordersFetch(calls);
    global.fetch = jest.fn(async (url: string, init: RequestInit = {}) => {
      if (url.endsWith('/operators/me')) {
        calls.push({ url, method: init.method ?? 'GET', body: undefined });
        return jsonResponse({ error: 'operator role required' }, 403);
      }
      return inner(url, init);
    }) as unknown as typeof fetch;

    // The app's own retry policy.
    const { client } = renderPage(defaultQueryRetry);

    expect(await screen.findByText('web-1')).toBeInTheDocument();
    // The query reports an error only once its retries are spent.
    await waitFor(() => expect(client.getQueryState(['marketplace', 'operator', 'me'])?.status).toBe('error'));
    expect(calls.filter((c) => c.url.endsWith('/operators/me'))).toHaveLength(1);
  });

  it('appends the next page of purchases with Load more', async () => {
    const calls: Call[] = [];
    // One order per page, whatever the limit.
    global.fetch = jest.fn(async (url: string, init: RequestInit = {}) => {
      calls.push({ url, method: init.method ?? 'GET', body: undefined });
      if (url.endsWith('/operators/me')) return jsonResponse({ error: 'operator not registered' }, 404);
      const offset = Number(new URL(url).searchParams.get('offset') ?? 0);
      const all = [activeOrder, endedOrder];
      return jsonResponse({ orders: all.slice(offset, offset + 1), limit: 1, offset, has_more: offset + 1 < all.length });
    }) as unknown as typeof fetch;

    renderPage();

    expect(await screen.findByText('web-1')).toBeInTheDocument();
    expect(screen.queryByText('batch-7')).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Load more orders' }));

    expect(await screen.findByText('batch-7')).toBeInTheDocument();
    expect(calls.map((c) => c.url).filter((u) => u.includes('/orders?'))).toEqual([
      'http://localhost:8090/api/marketplace/orders?role=buyer&limit=50&offset=0',
      'http://localhost:8090/api/marketplace/orders?role=buyer&limit=50&offset=1',
    ]);
    expect(screen.queryByRole('button', { name: 'Load more orders' })).not.toBeInTheDocument();
  });

  it('lists purchases with status, live VM state and the actions each allows', async () => {
    global.fetch = ordersFetch([]);

    renderPage();

    expect(await screen.findByText('web-1')).toBeInTheDocument();
    expect(screen.getByText('batch-7')).toBeInTheDocument();
    expect(screen.getByText('running')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Stop' })).toBeInTheDocument();
    expect(screen.getAllByRole('button', { name: 'Cancel' })).toHaveLength(1);
    expect(screen.getAllByRole('button', { name: 'Review' })).toHaveLength(1);
    // No operator profile, so there is no Sales tab.
    expect(screen.queryByRole('tab', { name: 'Sales' })).not.toBeInTheDocument();
  });

  it('cancels an active order after confirmation', async () => {
    const calls: Call[] = [];
    global.fetch = ordersFetch(calls);

    renderPage();
    await userEvent.click(await screen.findByRole('button', { name: 'Cancel' }));

    expect(screen.getByRole('heading', { name: 'Cancel web-1?' })).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'Cancel order' }));

    await waitFor(() => expect(screen.queryByRole('heading', { name: 'Cancel web-1?' })).not.toBeInTheDocument());
    expect(calls).toContainEqual({
      url: 'http://localhost:8090/api/marketplace/orders/order-active/cancel',
      method: 'POST',
      body: undefined,
    });
  });

  it('keeps the confirmation open and shows the server error when cancel fails', async () => {
    global.fetch = ordersFetch([], { cancelStatus: 409 });

    renderPage();
    await userEvent.click(await screen.findByRole('button', { name: 'Cancel' }));
    await userEvent.click(screen.getByRole('button', { name: 'Cancel order' }));

    expect(await screen.findByText('order is not active')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Cancel web-1?' })).toBeInTheDocument();
  });

  it('submits a review with the chosen rating and comment', async () => {
    const calls: Call[] = [];
    global.fetch = ordersFetch(calls);

    renderPage();
    await userEvent.click(await screen.findByRole('button', { name: 'Review' }));

    // Posting without a rating is refused locally.
    await userEvent.click(screen.getByRole('button', { name: 'Post review' }));
    expect(screen.getByText('Choose a rating from 1 to 5 stars.')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('radio', { name: '3 stars' }));
    await userEvent.keyboard('{ArrowRight}');
    expect(screen.getByRole('radio', { name: '4 stars' })).toHaveAttribute('aria-checked', 'true');
    await userEvent.type(screen.getByLabelText('Comment (optional)'), 'Fast and stable');
    await userEvent.click(screen.getByRole('button', { name: 'Post review' }));

    await waitFor(() => expect(screen.queryByRole('heading', { name: 'Review GPU box' })).not.toBeInTheDocument());
    expect(calls).toContainEqual({
      url: 'http://localhost:8090/api/marketplace/orders/order-ended/review',
      method: 'POST',
      body: { rating: 4, comment: 'Fast and stable' },
    });
  });

  it('opens an order detail with its price snapshot and timeline', async () => {
    const calls: Call[] = [];
    global.fetch = ordersFetch(calls);

    const { container } = renderPage();
    await screen.findByText('web-1');

    // The first row is the active order.
    await userEvent.click(screen.getAllByRole('button', { name: 'Details' })[0]);

    const dialog = await screen.findByRole('dialog');
    expect(within(dialog).getByRole('heading', { name: 'web-1' })).toBeInTheDocument();
    expect(within(dialog).getByText('Price snapshot')).toBeInTheDocument();
    expect(within(dialog).getByText('$0.0270')).toBeInTheDocument();
    expect(within(dialog).getByText('$0.0500')).toBeInTheDocument();
    expect(within(dialog).getByText('12.00%')).toBeInTheDocument();
    expect(within(dialog).getByText(/VM state:/)).toHaveTextContent('VM state: running');
    // Created and started share the day; both rows render it.
    expect(within(dialog).getAllByText('2026-11-01').length).toBeGreaterThanOrEqual(1);

    expect(calls).toContainEqual({
      url: 'http://localhost:8090/api/marketplace/orders/order-active',
      method: 'GET',
      body: undefined,
    });
    expect(await axe(container)).toHaveNoViolations();
  });

  it('has no detectable accessibility violations, including the review dialog', async () => {
    global.fetch = ordersFetch([]);

    const { container } = renderPage();
    await screen.findByText('web-1');
    expect(await axe(container)).toHaveNoViolations();

    await userEvent.click(screen.getByRole('button', { name: 'Review' }));
    await screen.findByRole('heading', { name: 'Review GPU box' });
    expect(await axe(container)).toHaveNoViolations();
  });
});
