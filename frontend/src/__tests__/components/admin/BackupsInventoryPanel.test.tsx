import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';

import BackupsInventoryPanel from '@/components/admin/BackupsInventoryPanel';

jest.mock('@/components/ui/dialog', () => ({
  Dialog: ({ open, children }: { open?: boolean; children: React.ReactNode }) =>
    open ? <>{children}</> : null,
  DialogContent: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DialogHeader: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DialogTitle: ({ children }: { children: React.ReactNode }) => <h2>{children}</h2>,
  DialogDescription: ({ children }: { children: React.ReactNode }) => <p>{children}</p>,
}));

jest.mock('@/components/ui/use-toast', () => {
  const toast = jest.fn();
  return { useToast: () => ({ toast }) };
});

jest.mock('@/lib/auth', () => ({
  authService: {
    getToken: jest.fn(() => 'test-token'),
  },
}));

function jsonResponse(payload: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => payload,
    text: async () => JSON.stringify(payload),
  } as Response;
}

const backupFixture = {
  id: 'b1',
  vm_id: 'vm-1',
  vm_name: 'web-01',
  organization_id: 'org-1',
  node_id: 'node-a',
  size_bytes: 1_073_741_824,
  sha256: 'abc123',
  status: 'completed',
  error: '',
  created_at: '2026-12-10T10:00:00Z',
  completed_at: '2026-12-10T10:01:00Z',
};

function renderPanel() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <BackupsInventoryPanel />
    </QueryClientProvider>,
  );
}

describe('BackupsInventoryPanel', () => {
  it('lists backups, shows a detail, and reports an import', async () => {
    const fetchMock = jest.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method || 'GET').toUpperCase();
      if (url.endsWith('/api/backups') && method === 'GET') {
        return jsonResponse({ backups: [backupFixture], limit: 100, truncated: false });
      }
      if (url.endsWith('/api/backups/import') && method === 'POST') {
        return jsonResponse({
          imported: [{ backup_id: 'b2', vm_name: 'db-01' }],
          skipped: [],
          rejected: [],
        });
      }
      if (url.endsWith('/api/backups/b1') && method === 'GET') {
        return jsonResponse({ ...backupFixture, path: '/var/lib/novacron/backups/b1.qcow2' });
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    });
    global.fetch = fetchMock as unknown as typeof fetch;

    renderPanel();

    expect(await screen.findByText('web-01')).toBeInTheDocument();
    expect(screen.getByText('1.0 GiB')).toBeInTheDocument();
    expect(screen.getByText('completed')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Details' }));
    expect(await screen.findByText('abc123')).toBeInTheDocument();
    expect(screen.getByText('/var/lib/novacron/backups/b1.qcow2')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: /Import backup files/ }));

    await waitFor(() =>
      expect(
        fetchMock.mock.calls.some(
          ([input, init]) => String(input).endsWith('/api/backups/import') && init?.method === 'POST',
        ),
      ).toBe(true),
    );
    expect(await screen.findByText(/Imported 1, skipped 0, rejected 0/)).toBeInTheDocument();
  });

  it('shows the honest empty state when the node holds no backups', async () => {
    global.fetch = jest.fn(async () =>
      jsonResponse({ backups: [], limit: 100, truncated: false }),
    ) as unknown as typeof fetch;

    renderPanel();

    expect(await screen.findByText(/No backups on this node yet/)).toBeInTheDocument();
  });
});
