import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';

import NodeMaintenancePanel from '@/components/admin/NodeMaintenancePanel';

jest.mock('@/components/ui/dialog', () => ({
  Dialog: ({ open, children }: { open?: boolean; children: React.ReactNode }) =>
    open ? <>{children}</> : null,
  DialogContent: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DialogHeader: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DialogTitle: ({ children }: { children: React.ReactNode }) => <h2>{children}</h2>,
  DialogDescription: ({ children }: { children: React.ReactNode }) => <p>{children}</p>,
  DialogFooter: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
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

const nodeFixture = {
  node_id: 'node-a',
  arch: 'amd64',
  cores: 8,
  mem_total_mb: 16384,
  mem_allocated_mb: 4096,
  storage_total_gb: 512,
  storage_free_gb: 256,
  vm_count: 2,
  reachable: true,
  link: null,
};

const clusterFixture = {
  nodes: [nodeFixture],
  aggregate: {
    cores: 8,
    mem_total_mb: 16384,
    mem_allocated_mb: 4096,
    storage_total_gb: 512,
    storage_free_gb: 256,
    vm_count: 2,
    nodes_reachable: 1,
    nodes_total: 1,
  },
  note: 'aggregate is the SUM of independent nodes',
};

const linksFixture = {
  links: [
    {
      node_id: 'node-b',
      reachable: true,
      rtt_ms: 12.5,
      rtt_stale: false,
      last_heartbeat: '2026-12-10T10:00:00Z',
      stale: false,
      inbound: {
        throughput_bps: 1_000_000_000,
        probe_bytes: 1024,
        measured_at: '2026-12-10T10:00:00Z',
        stale: false,
      },
      outbound: {
        throughput_bps: 500_000_000,
        probe_bytes: 1024,
        measured_at: '2026-12-10T10:00:00Z',
        stale: false,
      },
    },
  ],
};

const drainResult = {
  node_id: 'node-a',
  drain_state: 'draining',
  migration_ids: ['m-1', 'm-2'],
  vms_total: 2,
  vms_queued: 2,
  vms_unplaced: 0,
  vms_duplicating: 0,
};

function renderPanel() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <NodeMaintenancePanel />
    </QueryClientProvider>,
  );
}

describe('NodeMaintenancePanel', () => {
  it('renders capacity and links, then drains a node after confirmation', async () => {
    let detailCalls = 0;
    const fetchMock = jest.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method || 'GET').toUpperCase();
      if (url.endsWith('/api/cluster')) {
        return jsonResponse(clusterFixture);
      }
      if (url.endsWith('/api/cluster/nodes')) {
        return jsonResponse({ nodes: [nodeFixture] });
      }
      if (url.endsWith('/api/cluster/links')) {
        return jsonResponse(linksFixture);
      }
      if (url.endsWith('/api/nodes/node-a/drain') && method === 'POST') {
        return jsonResponse(drainResult, 202);
      }
      if (url.endsWith('/api/nodes/node-a') && method === 'GET') {
        detailCalls += 1;
        return jsonResponse({
          node_id: 'node-a',
          drain_state: detailCalls === 1 ? 'active' : 'drained',
          vm_count: 2,
        });
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    });
    global.fetch = fetchMock as unknown as typeof fetch;

    renderPanel();

    expect(await screen.findByText('node-a')).toBeInTheDocument();
    expect(screen.getByText('1.0 Gbit/s')).toBeInTheDocument();
    expect(screen.getByText('12.5 ms')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Inspect' }));
    expect(await screen.findByText(/drain state active/)).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: /Drain/ }));
    expect(screen.getByText('Drain node node-a')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /Start drain/ }));

    await waitFor(() =>
      expect(
        fetchMock.mock.calls.some(
          ([input, init]) =>
            String(input).endsWith('/api/nodes/node-a/drain') && init?.method === 'POST',
        ),
      ).toBe(true),
    );
    expect(await screen.findByText('Drain complete')).toBeInTheDocument();
    expect(screen.getByText('drained')).toBeInTheDocument();
  });

  it('shows the server message when the drain is refused', async () => {
    global.fetch = jest.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method || 'GET').toUpperCase();
      if (url.endsWith('/api/cluster')) {
        return jsonResponse(clusterFixture);
      }
      if (url.endsWith('/api/cluster/nodes')) {
        return jsonResponse({ nodes: [nodeFixture] });
      }
      if (url.endsWith('/api/cluster/links')) {
        return jsonResponse({ links: [] });
      }
      if (url.endsWith('/api/nodes/node-a/drain') && method === 'POST') {
        return jsonResponse({ error: 'node is already draining' }, 409);
      }
      if (url.endsWith('/api/nodes/node-a')) {
        return jsonResponse({ node_id: 'node-a', drain_state: 'draining', vm_count: 2 });
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    }) as unknown as typeof fetch;

    renderPanel();

    await screen.findByText('node-a');
    await userEvent.click(screen.getByRole('button', { name: /Drain/ }));
    await userEvent.click(screen.getByRole('button', { name: /Start drain/ }));

    expect(await screen.findByText('node is already draining')).toBeInTheDocument();
  });
});
