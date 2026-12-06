import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { axe, toHaveNoViolations } from 'jest-axe';

import CanonicalVMsPage from '@/components/vm/CanonicalVMsPage';

expect.extend(toHaveNoViolations);

jest.mock('@/components/auth/AuthGuard', () => ({
  __esModule: true,
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

jest.mock('@/hooks/useAuth', () => ({
  useAuth: () => ({ user: { role: 'viewer', roles: ['viewer'] } }),
}));

// One stable toast function, like the real module: a new jest.fn() per
// render would re-run every effect that lists toast as a dependency.
jest.mock('@/components/ui/use-toast', () => {
  const toast = jest.fn();
  return { useToast: () => ({ toast }) };
});

function vm(n: number) {
  return {
    id: `vm-${n}`,
    name: `vm ${n}`,
    state: 'stopped',
    node_id: 'node-a',
    created_at: '2026-12-01T10:00:00Z',
    updated_at: '2026-12-01T10:00:00Z',
  };
}

function respond(body: unknown) {
  return Promise.resolve({
    ok: true,
    status: 200,
    headers: new Headers(),
    json: () => Promise.resolve(body),
    text: () => Promise.resolve(JSON.stringify(body)),
  } as Response);
}

// GET /api/v1/vms serves two pages of 100 then a last page of 1.
function mockVMPages() {
  const urls: URL[] = [];
  global.fetch = jest.fn((input: RequestInfo | URL) => {
    const url = new URL(String(input));
    urls.push(url);
    const offset = Number(url.searchParams.get('offset') ?? '0');
    const limit = Number(url.searchParams.get('limit') ?? '100');
    const total = 201;
    const vms = Array.from({ length: Math.max(0, Math.min(limit, total - offset)) }, (_, i) => vm(offset + i));
    return respond({ vms, limit, offset, has_more: offset + vms.length < total });
  }) as jest.Mock;
  return urls;
}

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <CanonicalVMsPage />
    </QueryClientProvider>,
  );
}

describe('CanonicalVMsPage', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('loads further pages with "Load more VMs" until the server has no more, without axe violations', async () => {
    const urls = mockVMPages();
    const { container } = renderPage();

    expect(await screen.findByText('vm 99')).toBeInTheDocument();
    expect(screen.getByText('100 shown, more available')).toBeInTheDocument();
    expect(urls[0].pathname).toBe('/api/v1/vms');
    expect(urls[0].searchParams.get('limit')).toBe('100');
    expect(await axe(container)).toHaveNoViolations();

    fireEvent.click(screen.getByRole('button', { name: 'Load more VMs' }));
    expect(await screen.findByText('vm 199')).toBeInTheDocument();
    expect(urls[1].searchParams.get('offset')).toBe('100');

    fireEvent.click(screen.getByRole('button', { name: 'Load more VMs' }));
    expect(await screen.findByText('vm 200')).toBeInTheDocument();
    expect(urls[2].searchParams.get('offset')).toBe('200');
    expect(screen.getByText('201 total')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Load more VMs' })).not.toBeInTheDocument();
  });

  it('sends the name filter to the server', async () => {
    const urls = mockVMPages();
    renderPage();
    await screen.findByText('vm 0');

    fireEvent.change(screen.getByPlaceholderText('Search VMs by name'), { target: { value: 'web' } });
    await waitFor(() => expect(urls.some((u) => u.searchParams.get('q') === 'web')).toBe(true));
    const filtered = urls.find((u) => u.searchParams.get('q') === 'web')!;
    expect(filtered.searchParams.get('offset')).toBe('0');
  });

  it('shows the server error instead of an empty inventory', async () => {
    global.fetch = jest.fn(() =>
      Promise.resolve({
        ok: false,
        status: 500,
        headers: new Headers(),
        json: () => Promise.resolve({ error: 'failed to query VMs' }),
        text: () => Promise.resolve(JSON.stringify({ error: 'failed to query VMs' })),
      } as Response),
    ) as jest.Mock;
    renderPage();
    expect(await screen.findByText(/failed to query VMs/)).toBeInTheDocument();
    expect(screen.queryByText('No virtual machines matched the current filters.')).not.toBeInTheDocument();
  });
});
