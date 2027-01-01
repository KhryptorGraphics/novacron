import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import type * as ReactModule from 'react';
import type { ReactElement, ReactNode } from 'react';

import AnalyticsPage from '@/app/analytics/page';
import { networkApi } from '@/lib/api/networks';

// jsdom has no layout, so recharts draws nothing; show the series it was given.
jest.mock('recharts', () => {
  const Nothing = () => null;
  return {
    ResponsiveContainer: ({ children }: { children: ReactNode }) => <>{children}</>,
    LineChart: ({ data }: { data: unknown }) => <output aria-label="chart data">{JSON.stringify(data)}</output>,
    CartesianGrid: Nothing,
    Line: Nothing,
    Tooltip: Nothing,
    XAxis: Nothing,
    YAxis: Nothing,
  };
});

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
    let options: ReactNode = null;
    Children.forEach(children, (child) => {
      if (!isValidElement(child)) return;
      const element = child as ReactElement<{ 'aria-label'?: string }>;
      if (element.type === SelectTrigger) label = element.props['aria-label'];
      if (element.type === SelectContent) options = element;
    });
    return (
      <select aria-label={label} value={value} disabled={disabled} onChange={(e) => onValueChange?.(e.target.value)}>
        {options}
      </select>
    );
  }
  return { Select, SelectTrigger, SelectValue, SelectContent, SelectItem };
});

jest.mock('@/components/auth/AuthGuard', () => ({
  __esModule: true,
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

let mockVMs: { id: string; name: string; state: string }[] = [];

jest.mock('@/lib/api/hooks/useVMs', () => ({
  useVMs: () => ({
    items: mockVMs,
    isLoading: false,
  }),
}));

jest.mock('@/hooks/useVolumes', () => ({
  useVolumes: () => ({
    volumes: [{ id: 'vol-1', name: 'Primary', size: 100, tier: 'HOT', vmId: 'vm-1' }],
    loading: false,
  }),
}));

jest.mock('@/hooks/useSecurity', () => ({
  useSecurityMetrics: () => ({
    metrics: {
      securityScore: 92,
      complianceScore: 88,
      activeThreats: 2,
    },
    loading: false,
  }),
}));

jest.mock('@/lib/api/networks', () => ({
  networkApi: {
    listNetworks: jest.fn().mockResolvedValue([{ id: 'net-1', name: 'Production' }]),
  },
}));

const DEFAULT_VMS = [
  { id: 'vm-1', name: 'Alpha', state: 'running' },
  { id: 'vm-2', name: 'Beta', state: 'stopped' },
];

type HostPoint = {
  timestamp: string;
  cpuUsage: number | null;
  memoryUsage: number | null;
  diskUsage: number | null;
  networkUsage: number | null;
};

type VMPoint = {
  timestamp: string;
  cpu_usage: number | null;
  memory_usage: number | null;
};

const at = (minute: number, second = 0) => Date.UTC(2027, 0, 1, 12, minute, second);

const HOST_POINTS: HostPoint[] = [
  {
    timestamp: new Date(at(0)).toISOString(),
    cpuUsage: 20,
    memoryUsage: 40,
    diskUsage: 60,
    networkUsage: 1.5,
  },
  {
    timestamp: new Date(at(1)).toISOString(),
    cpuUsage: null,
    memoryUsage: 42.5,
    diskUsage: 60.5,
    networkUsage: null,
  },
];

const HOST_24H: HostPoint[] = [
  {
    timestamp: new Date(at(2)).toISOString(),
    cpuUsage: 30,
    memoryUsage: 50,
    diskUsage: 70,
    networkUsage: 2.5,
  },
];

const HOST_MAPPED = [
  { time: at(0), cpu: 20, memory: 40, disk: 60, network: 1.5 },
  { time: at(1), cpu: null, memory: 42.5, disk: 60.5, network: null },
];

const VM_POINTS: VMPoint[] = [
  { timestamp: new Date(at(0)).toISOString(), cpu_usage: 10, memory_usage: 30 },
  { timestamp: new Date(at(0, 30)).toISOString(), cpu_usage: null, memory_usage: 31.5 },
];

const VM_24H: VMPoint[] = [
  { timestamp: new Date(at(3)).toISOString(), cpu_usage: 25, memory_usage: 55 },
];

const VM_MAPPED = [
  { time: at(0), cpu: 10, memory: 30 },
  { time: at(0, 30), cpu: null, memory: 31.5 },
];

const VM_24H_MAPPED = [{ time: at(3), cpu: 25, memory: 55 }];

function jsonResponse(payload: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => payload,
    text: async () => JSON.stringify(payload),
  } as Response;
}

type FetchOptions = {
  hostPoints?: HostPoint[];
  hostPointsFor?: (seconds: string) => HostPoint[];
  hostError?: boolean;
  vmPoints?: VMPoint[];
  vmPointsFor?: (range: string) => VMPoint[];
  vmError?: string;
  nullCurrents?: boolean;
};

function mockFetch(options: FetchOptions = {}) {
  const urls: string[] = [];
  global.fetch = jest.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    urls.push(url);

    if (url.includes('/monitoring/metrics')) {
      if (options.hostError) return jsonResponse({ error: 'monitoring down' }, 500);
      const seconds = new URL(url).searchParams.get('timeRange') ?? '';
      const points = options.hostPointsFor ? options.hostPointsFor(seconds) : options.hostPoints ?? [];
      return jsonResponse({
        currentCpuUsage: options.nullCurrents ? null : 22.4,
        currentMemoryUsage: options.nullCurrents ? null : 47.8,
        currentDiskUsage: options.nullCurrents ? null : 59.1,
        currentNetworkUsage: options.nullCurrents ? null : 12.2,
        history: { rangeSeconds: Number(seconds), bucketSeconds: 60, points },
      });
    }

    const vmMatch = url.match(/\/api\/v1\/vms\/([^/]+)\/metrics\/history\?range=([^&]+)/);
    if (vmMatch) {
      if (options.vmError) return jsonResponse({ error: options.vmError }, 500);
      const range = vmMatch[2];
      const points = options.vmPointsFor ? options.vmPointsFor(range) : options.vmPoints ?? [];
      return jsonResponse({ id: vmMatch[1], range, step_seconds: 30, points });
    }

    return jsonResponse({});
  }) as unknown as typeof fetch;
  return urls;
}

function chartData(container: HTMLElement) {
  return JSON.parse(within(container).getByLabelText('chart data').textContent ?? '');
}

describe('AnalyticsPage', () => {
  beforeEach(() => {
    mockVMs = DEFAULT_VMS;
    mockFetch();
    (networkApi.listNetworks as jest.Mock).mockResolvedValue([{ id: 'net-1', name: 'Production' }]);
  });

  afterEach(() => {
    jest.resetAllMocks();
  });

  it('charts host history and the default VM history from recorded samples', async () => {
    const urls = mockFetch({ hostPoints: HOST_POINTS, vmPoints: VM_POINTS });
    render(<AnalyticsPage />);

    expect(screen.getByText('Analytics')).toBeInTheDocument();
    expect(screen.queryByText(/Historical trends are intentionally unavailable/i)).not.toBeInTheDocument();

    const hostChart = await screen.findByRole('img', {
      name: 'Host CPU, memory and disk usage over the last 1h',
    });
    expect(chartData(hostChart)).toEqual(HOST_MAPPED);
    expect(
      screen.getByRole('img', { name: 'Host network usage over the last 1h' }),
    ).toBeInTheDocument();

    const vmChart = await screen.findByRole('img', {
      name: 'CPU and memory usage over the last 1h',
    });
    expect(chartData(vmChart)).toEqual(VM_MAPPED);

    expect(urls).toContainEqual(expect.stringMatching(/\/api\/v1\/monitoring\/metrics\?timeRange=3600$/));
    expect(urls).toContainEqual(expect.stringMatching(/\/api\/v1\/vms\/vm-1\/metrics\/history\?range=1h$/));
  });

  it('requests the chosen range for host and VM history', async () => {
    const urls = mockFetch({
      hostPointsFor: (seconds) => (seconds === '86400' ? HOST_24H : HOST_POINTS),
      vmPointsFor: (range) => (range === '24h' ? VM_24H : VM_POINTS),
    });
    render(<AnalyticsPage />);

    await screen.findByRole('img', { name: 'Host CPU, memory and disk usage over the last 1h' });
    await screen.findByRole('img', { name: 'CPU and memory usage over the last 1h' });

    const button = screen.getByRole('button', { name: '24h' });
    await userEvent.click(button);
    expect(button).toHaveAttribute('aria-pressed', 'true');

    await waitFor(() => {
      expect(urls).toContainEqual(expect.stringMatching(/\/api\/v1\/monitoring\/metrics\?timeRange=86400$/));
    });
    await waitFor(() => {
      expect(urls).toContainEqual(expect.stringMatching(/\/api\/v1\/vms\/vm-1\/metrics\/history\?range=24h$/));
    });

    const hostChart = await screen.findByRole('img', {
      name: 'Host CPU, memory and disk usage over the last 24h',
    });
    expect(chartData(hostChart)).toEqual([
      { time: at(2), cpu: 30, memory: 50, disk: 70, network: 2.5 },
    ]);

    const vmChart = await screen.findByRole('img', {
      name: 'CPU and memory usage over the last 24h',
    });
    expect(chartData(vmChart)).toEqual(VM_24H_MAPPED);
  });

  it('shows empty states when no host or VM samples were recorded', async () => {
    mockFetch({ hostPoints: [], vmPoints: [] });
    render(<AnalyticsPage />);

    expect(
      await screen.findByText('No host metric samples were recorded in the last 1h.'),
    ).toBeInTheDocument();
    expect(
      await screen.findByText('No samples were recorded for this VM in the last 1h.'),
    ).toBeInTheDocument();
  });

  it('surfaces a host metrics request failure', async () => {
    mockFetch({ hostError: true, vmPoints: VM_POINTS });
    render(<AnalyticsPage />);

    expect(await screen.findByText('Analytics load failed')).toBeInTheDocument();
    expect(screen.getByText('Monitoring request failed with 500')).toBeInTheDocument();
  });

  it('keeps the host chart when only the VM history fails', async () => {
    mockFetch({ hostPoints: HOST_POINTS, vmError: 'history unavailable' });
    render(<AnalyticsPage />);

    expect(
      await screen.findByText('VM metrics history could not be loaded: history unavailable'),
    ).toBeInTheDocument();
    expect(
      await screen.findByRole('img', { name: 'Host CPU, memory and disk usage over the last 1h' }),
    ).toBeInTheDocument();
  });

  it('offers no VM chart or VM history request when there are no VMs', async () => {
    mockVMs = [];
    const urls = mockFetch({ hostPoints: HOST_POINTS });
    render(<AnalyticsPage />);

    expect(await screen.findByText('No virtual machines are available to chart.')).toBeInTheDocument();
    await screen.findByRole('img', { name: 'Host CPU, memory and disk usage over the last 1h' });
    expect(urls.some((url) => url.includes('/metrics/history'))).toBe(false);
  });

  it('requests the selected VM history when the VM picker changes', async () => {
    const urls = mockFetch({ hostPoints: [], vmPoints: VM_POINTS });
    render(<AnalyticsPage />);

    await screen.findByRole('img', { name: 'CPU and memory usage over the last 1h' });
    await userEvent.selectOptions(screen.getByLabelText('Virtual machine'), 'vm-2');

    await waitFor(() => {
      expect(urls).toContainEqual(expect.stringMatching(/\/api\/v1\/vms\/vm-2\/metrics\/history\?range=1h$/));
    });
  });

  it('renders without crashing when monitoring metrics are null', async () => {
    mockFetch({ nullCurrents: true });

    render(<AnalyticsPage />);

    await waitFor(() => {
      expect(screen.getByText('Virtual machines')).toBeInTheDocument();
    });

    expect((await screen.findAllByText('N/A')).length).toBeGreaterThan(0);
  });
});
