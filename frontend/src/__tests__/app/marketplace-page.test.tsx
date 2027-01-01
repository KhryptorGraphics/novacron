import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { axe, toHaveNoViolations } from 'jest-axe';

import MarketplacePage from '@/app/marketplace/page';

expect.extend(toHaveNoViolations);

jest.mock('@/components/auth/AuthGuard', () => ({
  __esModule: true,
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

// Filters are read from and written to the URL query string.
let mockSearch = new URLSearchParams();
const mockReplace = jest.fn();
const mockPush = jest.fn();
jest.mock('next/navigation', () => ({
  useSearchParams: () => mockSearch,
  usePathname: () => '/marketplace',
  useRouter: () => ({ replace: mockReplace, push: mockPush }),
}));

// Plain functions (not jest.fn) so no reset between tests drops the token.
jest.mock('@/lib/auth', () => ({
  authService: {
    getToken: () => 'test-token',
    getCurrentUser: () => ({ role: 'operator', roles: [] }),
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

const baseOffer = {
  operator_organization_id: 'org-1',
  operator_name: 'Acme Compute',
  node_id: 'fab-a',
  description: 'Fast NVMe nodes',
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
    mem_total_mb: 32768,
    mem_available_mb: 16384,
    storage_free_gb: 500,
    reachable: true,
  },
  link: { rtt_ms: 2.5, throughput_bps: 940e6 },
};

const gpuOffer = {
  ...baseOffer,
  id: 'offer-gpu',
  title: 'GPU box',
  tags: ['gpu', 'eu-west'],
  usd_per_vcpu_hour: 0.027,
  rating_avg: 4.5,
  rating_count: 2,
};

const plainOffer = {
  ...baseOffer,
  id: 'offer-plain',
  title: 'Plain box',
  tags: ['budget'],
  usd_per_vcpu_hour: 0.01,
  rating_avg: 0,
  rating_count: 0,
};

// offersFetch answers GET /offers, narrowing by the q parameter the way the
// server does.
function offersFetch() {
  return jest.fn(async (url: string) => {
    const query = new URL(url, 'http://localhost').searchParams;
    const q = (query.get('q') ?? '').toLowerCase();
    const offers = [gpuOffer, plainOffer].filter(
      (o) => !q || o.title.toLowerCase().includes(q) || o.tags.some((t) => t.includes(q)),
    );
    return jsonResponse({ offers });
  }) as unknown as typeof fetch;
}

function renderPage() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <MarketplacePage />
    </QueryClientProvider>,
  );
}

describe('MarketplacePage', () => {
  beforeEach(() => {
    mockSearch = new URLSearchParams();
    mockReplace.mockClear();
  });

  it('renders active offers with price, operator and rating', async () => {
    global.fetch = offersFetch();

    renderPage();

    expect(await screen.findByText('GPU box')).toBeInTheDocument();
    expect(screen.getByText('Plain box')).toBeInTheDocument();
    expect(screen.getByText('$0.0270')).toBeInTheDocument();
    expect(screen.getAllByText('by Acme Compute')).toHaveLength(2);
    expect(screen.getByRole('img', { name: 'Rated 4.5 out of 5 from 2 reviews' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Deploy GPU box' })).toBeEnabled();
    expect(global.fetch).toHaveBeenCalledWith(
      'http://localhost:8090/api/marketplace/offers?sort=price&limit=50&offset=0',
      expect.objectContaining({ headers: expect.objectContaining({ Authorization: 'Bearer test-token' }) }),
    );
  });

  it('appends the next page of offers with Load more until the server has no more', async () => {
    // The fake pages one offer at a time, whatever the limit.
    const fetchMock = jest.fn(async (url: string) => {
      const offset = Number(new URL(url, 'http://localhost').searchParams.get('offset') ?? 0);
      const all = [gpuOffer, plainOffer];
      return jsonResponse({ offers: all.slice(offset, offset + 1), limit: 1, offset, has_more: offset + 1 < all.length });
    });
    global.fetch = fetchMock as unknown as typeof fetch;

    renderPage();

    expect(await screen.findByText('GPU box')).toBeInTheDocument();
    expect(screen.queryByText('Plain box')).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Load more offers' }));

    expect(await screen.findByText('Plain box')).toBeInTheDocument();
    expect(screen.getByText('GPU box')).toBeInTheDocument();
    expect(fetchMock).toHaveBeenLastCalledWith(
      'http://localhost:8090/api/marketplace/offers?sort=price&limit=50&offset=1',
      expect.anything(),
    );
    expect(screen.queryByRole('button', { name: 'Load more offers' })).not.toBeInTheDocument();
  });

  it('narrows the offers with the search filter and records it in the URL', async () => {
    global.fetch = offersFetch();

    renderPage();
    await screen.findByText('Plain box');

    await userEvent.type(screen.getByLabelText('Search'), 'gpu');

    await waitFor(() => expect(screen.queryByText('Plain box')).not.toBeInTheDocument());
    expect(screen.getByText('GPU box')).toBeInTheDocument();
    expect(global.fetch).toHaveBeenCalledWith(
      'http://localhost:8090/api/marketplace/offers?q=gpu&sort=price&limit=50&offset=0',
      expect.anything(),
    );
    expect(mockReplace).toHaveBeenCalledWith('/marketplace?q=gpu', { scroll: false });
  });

  it('sends a zero price ceiling, which the server applies', async () => {
    mockSearch = new URLSearchParams('max_price=0');
    global.fetch = offersFetch();

    renderPage();

    await waitFor(() =>
      expect(global.fetch).toHaveBeenCalledWith(
        'http://localhost:8090/api/marketplace/offers?max_price=0&sort=price&limit=50&offset=0',
        expect.anything(),
      ),
    );
  });

  it('shows the empty state and clears the filters', async () => {
    mockSearch = new URLSearchParams('q=nothing-matches');
    global.fetch = offersFetch();

    renderPage();

    expect(await screen.findByText('No offers match')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'Clear filters' }));

    expect(await screen.findByText('GPU box')).toBeInTheDocument();
    expect(screen.getByLabelText('Search')).toHaveValue('');
  });

  it('shows the error and retries', async () => {
    let calls = 0;
    global.fetch = jest.fn(async () => {
      calls += 1;
      return calls === 1
        ? jsonResponse({ error: 'catalog unavailable' }, 500)
        : jsonResponse({ offers: [gpuOffer] });
    }) as unknown as typeof fetch;

    renderPage();

    expect(await screen.findByText('catalog unavailable')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'Retry' }));

    expect(await screen.findByText('GPU box')).toBeInTheDocument();
    expect(screen.queryByText('catalog unavailable')).not.toBeInTheDocument();
  });

  it('opens the deploy dialog with the estimated price and no accessibility violations', async () => {
    global.fetch = offersFetch();

    const { container } = renderPage();
    await userEvent.click(await screen.findByRole('button', { name: 'Deploy GPU box' }));

    expect(await screen.findByRole('heading', { name: 'Deploy on GPU box' })).toBeInTheDocument();
    expect(screen.getByText('$0.0270 / hour')).toBeInTheDocument();
    expect(screen.getByRole('slider', { name: 'vCPUs' })).toHaveAttribute('aria-valuenow', '1');
    expect(await axe(container)).toHaveNoViolations();
  });

  it('places an order from the deploy dialog and routes to the orders page', async () => {
    const posted: unknown[] = [];
    const listing = offersFetch();
    global.fetch = jest.fn(async (url: string, init: RequestInit = {}) => {
      if (init.method === 'POST' && url.endsWith('/api/marketplace/orders')) {
        posted.push(JSON.parse(String(init.body)));
        return jsonResponse({ id: 'order-1', name: 'web-1', status: 'active', node_id: 'fab-a' }, 201);
      }
      return listing(url, init);
    }) as unknown as typeof fetch;

    renderPage();
    await userEvent.click(await screen.findByRole('button', { name: 'Deploy GPU box' }));
    await userEvent.type(screen.getByLabelText('Name'), 'web-1');
    // Image choice (a bare name from GET /api/images) is covered by DeployDialog.test.tsx;
    // left unset the order asks for a blank disk.
    await userEvent.click(screen.getByRole('button', { name: 'Place order' }));

    await waitFor(() => expect(mockPush).toHaveBeenCalledWith('/marketplace/orders'));
    expect(posted).toEqual([
      { offer_id: 'offer-gpu', name: 'web-1', vcpus: 1, memory_mb: 1024, disk_size_gb: 10, image: '' },
    ]);
  });

  it('keeps the deploy dialog open with the server message when the order is refused', async () => {
    const listing = offersFetch();
    global.fetch = jest.fn(async (url: string, init: RequestInit = {}) =>
      init.method === 'POST' ? jsonResponse({ error: 'offer node has no capacity' }, 409) : listing(url, init),
    ) as unknown as typeof fetch;

    renderPage();
    await userEvent.click(await screen.findByRole('button', { name: 'Deploy GPU box' }));
    await userEvent.type(screen.getByLabelText('Name'), 'web-1');
    await userEvent.click(screen.getByRole('button', { name: 'Place order' }));

    expect(await screen.findByText('offer node has no capacity')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Deploy on GPU box' })).toBeInTheDocument();
    expect(mockPush).not.toHaveBeenCalled();
  });

  it('has no detectable accessibility violations', async () => {
    global.fetch = offersFetch();

    const { container } = renderPage();
    await screen.findByText('GPU box');

    expect(await axe(container)).toHaveNoViolations();
  });
});
