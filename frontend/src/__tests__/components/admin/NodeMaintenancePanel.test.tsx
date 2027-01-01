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
          jobs_running: detailCalls === 1 ? 1 : 0,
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
    expect(await screen.findByText('2 VMs · drain state active · running jobs: 1')).toBeInTheDocument();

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

  it('shows a drained node and returns it to service after confirmation', async () => {
    let drainState = 'drained';
    const fetchMock = jest.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method || 'GET').toUpperCase();
      if (url.endsWith('/api/cluster')) {
        return jsonResponse(clusterFixture);
      }
      if (url.endsWith('/api/cluster/nodes')) {
        return jsonResponse({
          nodes: [drainState === 'active' ? nodeFixture : { ...nodeFixture, drain_state: drainState }],
        });
      }
      if (url.endsWith('/api/cluster/links')) {
        return jsonResponse({ links: [] });
      }
      if (url.endsWith('/api/nodes/node-a/activate') && method === 'POST') {
        drainState = 'active';
        return jsonResponse({ node_id: 'node-a', drain_state: 'active', migrations_cancelled: 0, vms_restored: 0 });
      }
      if (url.endsWith('/api/nodes/node-a')) {
        return jsonResponse({ node_id: 'node-a', drain_state: drainState, vm_count: 0 });
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    });
    global.fetch = fetchMock as unknown as typeof fetch;

    renderPanel();

    expect(await screen.findByText('drained')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Drain' })).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Return to service' }));
    const activated = () =>
      fetchMock.mock.calls.filter(([input]) => String(input).endsWith('/api/nodes/node-a/activate'));
    expect(activated()).toHaveLength(0);
    expect(screen.getByText('Return node node-a to service')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'Confirm' }));

    expect(await screen.findByText('active')).toBeInTheDocument();
    expect(activated()).toHaveLength(1);
    expect(screen.getByRole('button', { name: 'Drain' })).toBeInTheDocument();
  });

  it('does not guess the state of a peer that cannot be asked', async () => {
    global.fetch = jest.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method || 'GET').toUpperCase();
      if (url.endsWith('/api/cluster')) {
        return jsonResponse(clusterFixture);
      }
      if (url.endsWith('/api/cluster/nodes')) {
        return jsonResponse({
          nodes: [
            { ...nodeFixture, drain_state: 'drained' },
            { ...nodeFixture, node_id: 'node-b', reachable: false },
          ],
        });
      }
      if (url.endsWith('/api/cluster/links')) {
        return jsonResponse({ links: [] });
      }
      if (url.endsWith('/api/nodes/node-a/activate') && method === 'POST') {
        return jsonResponse({ error: 'node "node-a" did not answer; retry when it is reachable' }, 409);
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    }) as unknown as typeof fetch;

    renderPanel();

    expect(await screen.findByText('unknown')).toBeInTheDocument();
    expect(screen.queryByText('active')).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Return to service' }));
    await userEvent.click(screen.getByRole('button', { name: 'Confirm' }));

    expect(await screen.findByText('Return to service was refused')).toBeInTheDocument();
    expect(screen.getByText('node "node-a" did not answer; retry when it is reachable')).toBeInTheDocument();
  });
});
