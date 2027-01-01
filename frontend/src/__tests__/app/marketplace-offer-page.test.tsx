import { render, screen } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';

import OfferPage from '@/app/marketplace/offers/[id]/page';

jest.mock('@/components/auth/AuthGuard', () => ({
  __esModule: true,
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

jest.mock('next/navigation', () => ({
  useParams: () => ({ id: 'offer-1' }),
  useRouter: () => ({ push: jest.fn() }),
}));

jest.mock('@/lib/auth', () => ({
  authService: {
    getToken: () => 'test-token',
    getCurrentUser: () => ({ role: 'operator', roles: [] }),
  },
}));

const offer = {
  id: 'offer-1',
  operator_organization_id: 'org-1',
  operator_name: 'Acme Compute',
  node_id: 'fab-a',
  title: 'GPU box',
  description: '',
  tags: [],
  usd_per_vcpu_hour: 0.027,
  usd_per_gb_egress: 0.05,
  usd_per_migration: 0.5,
  max_vcpus: 8,
  max_memory_mb: 16384,
  max_disk_gb: 200,
  status: 'active',
  created_at: '2026-11-01T00:00:00Z',
  updated_at: '2026-11-01T00:00:00Z',
  node: { arch: 'amd64', cores: 16, mem_total_mb: 32768, mem_available_mb: 16384, storage_free_gb: 500, reachable: true },
  rating_avg: 0,
  rating_count: 0,
  reviews: [],
};

function renderOffer(link: Record<string, number> | null) {
  global.fetch = jest.fn(async () => ({
    ok: true,
    status: 200,
    json: async () => ({ ...offer, link }),
    text: async () => JSON.stringify({ ...offer, link }),
  })) as unknown as typeof fetch;
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <OfferPage />
    </QueryClientProvider>,
  );
}

const figure = async (label: string) => (await screen.findByText(label)).nextElementSibling;

describe('Marketplace offer page', () => {
  it('says not measured for the half of the link the server left out', async () => {
    renderOffer({ rtt_ms: 2.5 });

    expect(await figure('Round trip')).toHaveTextContent('2.5 ms');
    expect(await figure('Throughput')).toHaveTextContent('not measured');
  });

  it('says not measured for both when the node has no measured link', async () => {
    renderOffer(null);

    expect(await figure('Round trip')).toHaveTextContent('not measured');
    expect(await figure('Throughput')).toHaveTextContent('not measured');
  });
});
