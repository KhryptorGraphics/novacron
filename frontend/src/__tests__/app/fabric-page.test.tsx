import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe, toHaveNoViolations } from 'jest-axe';

import FabricPage from '@/app/fabric/page';

expect.extend(toHaveNoViolations);

jest.mock('@/components/auth/AuthGuard', () => ({
  __esModule: true,
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

// One stable toast function, like the real module: a new jest.fn() per
// render would re-run every effect that lists toast as a dependency.
jest.mock('@/components/ui/use-toast', () => {
  const toast = jest.fn();
  return { useToast: () => ({ toast }) };
});

const nodeFixtures = [
  {
    node_id: 'node-a',
    addr: '10.0.0.5:18090',
    arch: 'arm64',
    cores: 14,
    mem_total_mb: 131072,
    mem_allocated_mb: 16384,
    storage_total_gb: 3752,
    storage_free_gb: 912,
    vm_count: 3,
    reachable: true,
    link: null,
  },
  {
    node_id: 'node-b',
    addr: '127.0.0.1:18091',
    arch: 'amd64',
    cores: 8,
    mem_total_mb: 65536,
    mem_allocated_mb: 0,
    storage_total_gb: 1024,
    storage_free_gb: 512,
    vm_count: 0,
    reachable: false,
    link: { rtt_ms: 12.5, last_heartbeat: '2026-09-20T11:00:00Z', stale: true },
  },
];

const jobFixtures = [
  {
    job_id: 'job-1',
    name: 'echo',
    command: '/bin/echo',
    status: 'running',
    node_id: 'node-a',
    vm_id: 'vm-1',
    created_at: '2026-09-20T11:29:24Z',
  },
];

const transferFixtures = [
  {
    transfer_id: 'tr-1',
    status: 'running',
    kind: 'data',
    target_node: 'node-b',
    bytes_total: 1048576,
    bytes_moved: 262144,
    measured_bps: 1048576,
    compression: 'zstd-multifd',
    eta_seconds: 1,
  },
];

function jsonResponse(payload: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => payload,
    text: async () => JSON.stringify(payload),
  } as Response;
}

function mockFabricFetch() {
  const fetchMock = jest.fn(async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = typeof input === 'string' ? input : input.toString();
    const method = (init?.method || 'GET').toUpperCase();

    if (url.endsWith('/api/cluster/nodes')) {
      return jsonResponse({ nodes: nodeFixtures });
    }

    if (url.endsWith('/api/compute/jobs') && method === 'GET') {
      return jsonResponse({ jobs: jobFixtures });
    }

    if (url.endsWith('/api/compute/jobs') && method === 'POST') {
      return jsonResponse(
        {
          job_id: 'job-9',
          vm_id: 'vm-9',
          node_id: 'node-a',
          status: 'running',
          placement: { decision: 'node-a', cost_estimate_s: 4, reason: 'node-a has the lowest measured rtt' },
        },
        201,
      );
    }

    if (url.endsWith('/cancel')) {
      return jsonResponse({ cancelled: true, status: 'cancelled' });
    }

    const detailMatch = url.match(/\/api\/compute\/jobs\/([^/]+)$/);
    if (detailMatch && method === 'GET') {
      return jsonResponse({
        ...jobFixtures[0],
        job_id: detailMatch[1],
        logs: { stdout: `job ${detailMatch[1]} finished\n`, stderr: '' },
      });
    }

    if (url.endsWith('/api/transfers')) {
      return jsonResponse({ transfers: transferFixtures });
    }

    const transferMatch = url.match(/\/api\/transfers\/([^/]+)$/);
    if (transferMatch && method === 'GET') {
      return jsonResponse({
        ...transferFixtures[0],
        transfer_id: transferMatch[1],
        decision_inputs: {
          link_bps: 100e6,
          link_measured: true,
          sample_ratio: 2.05,
          sample_bytes: 1048576,
          threshold_bps: 500e6,
          threshold_ratio: 1.3,
          reason: 'link 100.0 Mbps below 500 Mbps and sample compresses 2.05x — zstd multifd',
        },
      });
    }

    throw new Error(`Unexpected fetch: ${method} ${url}`);
  });

  global.fetch = fetchMock as unknown as typeof fetch;
  return fetchMock;
}

describe('FabricPage', () => {
  beforeEach(() => {
    // Job submission is shown to admins only (the server enforces the same gate).
    window.localStorage.setItem('authUser', JSON.stringify({ id: 'u1', email: 'admin@test.local', role: 'admin' }));
  });

  afterEach(() => {
    jest.clearAllMocks();
    window.localStorage.clear();
  });

  it('renders nodes without the admin-only addr and vm_count fields', async () => {
    window.localStorage.setItem('authUser', JSON.stringify({ id: 'u2', email: 'viewer@test.local', role: 'viewer' }));
    const fetchMock = mockFabricFetch();
    const base = fetchMock.getMockImplementation()!;
    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const response = await base(input, init);
      if (!String(input).includes('/api/cluster/nodes')) {
        return response;
      }
      const payload = await response.json();
      const strip = (node: Record<string, unknown>) => {
        const { addr: _addr, vm_count: _vmCount, ...rest } = node;
        return rest;
      };
      const stripped = Array.isArray(payload) ? payload.map(strip) : { ...payload, nodes: payload.nodes.map(strip) };
      return jsonResponse(stripped);
    });
    render(<FabricPage />);

    expect(await screen.findByText('arm64')).toBeInTheDocument();
    expect(screen.queryByText('10.0.0.5:18090')).toBeNull();
    expect(screen.getAllByText('—').length).toBeGreaterThan(0);
  });

  it('hides job submission and disables cancel for a viewer', async () => {
    window.localStorage.setItem('authUser', JSON.stringify({ id: 'u2', email: 'viewer@test.local', role: 'viewer' }));
    mockFabricFetch();
    const user = userEvent.setup();
    render(<FabricPage />);

    expect(await screen.findByRole('button', { name: 'job-1' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /submit job/i })).toBeNull();
    expect(screen.getByText(/restricted to admins/i)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'job-1' }));
    expect(await screen.findByRole('button', { name: /cancel job/i })).toBeDisabled();
  });

  it('renders live nodes, their link profiles, jobs and transfers', async () => {
    mockFabricFetch();
    render(<FabricPage />);

    expect(screen.getByText('Fabric')).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText('10.0.0.5:18090')).toBeInTheDocument();
    });

    expect(screen.getByText('127.0.0.1:18091')).toBeInTheDocument();
    expect(screen.getByText('arm64')).toBeInTheDocument();
    expect(screen.getByText('amd64')).toBeInTheDocument();
    expect(screen.getByText('114688 MB free')).toBeInTheDocument();
    expect(screen.getByText('131072 MB total · 16384 MB allocated')).toBeInTheDocument();
    expect(screen.getByText('912 GB free')).toBeInTheDocument();
    expect(screen.getByText('reachable')).toBeInTheDocument();
    expect(screen.getByText('unreachable')).toBeInTheDocument();
    expect(screen.getByText('No link profile')).toBeInTheDocument();
    // The page's stale-link copy changed in b35a3520 ("directional link
    // estimates"); this assertion still pinned the pre-b35a3520 wording.
    expect(screen.getByText('Directional rates stale or incomplete')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'job-1' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'tr-1' })).toBeInTheDocument();
  });

  it('POSTs the submitted job as JSON to the compute jobs endpoint', async () => {
    const fetchMock = mockFabricFetch();
    const user = userEvent.setup();
    render(<FabricPage />);

    await waitFor(() => {
      expect(screen.getByText('10.0.0.5:18090')).toBeInTheDocument();
    });

    await user.type(screen.getByLabelText('Command'), '/bin/echo');
    await user.type(screen.getByLabelText('Arguments'), 'hello "two words"');
    await user.type(screen.getByLabelText('Environment'), 'LOG_LEVEL=debug\nRETRIES=3');
    await user.type(screen.getByLabelText('memory_mb'), '512');
    await user.click(screen.getByRole('button', { name: /submit job/i }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        'http://localhost:8090/api/compute/jobs',
        expect.objectContaining({
          method: 'POST',
          body: JSON.stringify({
            command: '/bin/echo',
            args: ['hello', 'two words'],
            env: { LOG_LEVEL: 'debug', RETRIES: '3' },
            memory_mb: 512,
          }),
        }),
      );
    });
  });

  it('blocks submission when an environment line is not KEY=VALUE', async () => {
    const fetchMock = mockFabricFetch();
    const user = userEvent.setup();
    render(<FabricPage />);

    await waitFor(() => {
      expect(screen.getByText('10.0.0.5:18090')).toBeInTheDocument();
    });

    await user.type(screen.getByLabelText('Command'), '/bin/echo');
    await user.type(screen.getByLabelText('Environment'), 'BROKEN LINE');
    await user.click(screen.getByRole('button', { name: /submit job/i }));

    expect(await screen.findByText(/is not KEY=VALUE/)).toBeInTheDocument();
    expect(fetchMock.mock.calls.filter((call) => call[1]?.method === 'POST')).toHaveLength(0);
  });

  it('loads the selected job log tail and cancels the job', async () => {
    const fetchMock = mockFabricFetch();
    const user = userEvent.setup();
    render(<FabricPage />);

    await waitFor(() => {
      expect(screen.getByText('10.0.0.5:18090')).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: 'job-1' }));

    expect(await screen.findByText('job job-1 finished')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /cancel job/i }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        'http://localhost:8090/api/compute/jobs/job-1/cancel',
        expect.objectContaining({ method: 'POST' }),
      );
    });
  });

  it('shows the decision inputs the server sends, rates in bits per second', async () => {
    mockFabricFetch();
    const user = userEvent.setup();
    render(<FabricPage />);

    await user.click(await screen.findByRole('button', { name: 'tr-1' }));

    const value = (label: string) => screen.getByText(label).nextElementSibling;
    expect(await screen.findByText('threshold_bps')).toBeInTheDocument();
    expect(value('link_bps')).toHaveTextContent('100.0 Mbps');
    expect(value('threshold_bps')).toHaveTextContent('500.0 Mbps');
    expect(value('threshold_ratio')).toHaveTextContent('1.3');
  });

  it('has no detectable accessibility violations', async () => {
    mockFabricFetch();
    const { container } = render(<FabricPage />);

    await waitFor(() => {
      expect(screen.getByText('10.0.0.5:18090')).toBeInTheDocument();
    });

    expect(await axe(container)).toHaveNoViolations();
  });
});