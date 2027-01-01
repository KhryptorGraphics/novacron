import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';

import MonitoringDashboard from '@/components/monitoring/MonitoringDashboard';

const mockToast = jest.fn();
jest.mock('@/components/ui/use-toast', () => ({
  useToast: () => ({ toast: mockToast }),
}));

let mockRole = 'operator';

jest.mock('@/lib/auth', () => ({
  authService: {
    getToken: jest.fn(() => 'test-token'),
    getCurrentUser: () => ({ role: mockRole, roles: [] }),
  },
}));

// No sockets or canvases in jsdom: the live channels are left out and each
// chart renders the data it was given.
jest.mock('react-use-websocket', () => ({
  __esModule: true,
  default: () => ({ lastMessage: null }),
}));
jest.mock('react-chartjs-2', () => ({
  Line: ({ data }: { data: unknown }) => <pre data-testid="line-chart">{JSON.stringify(data)}</pre>,
  Bar: ({ data }: { data: unknown }) => <pre data-testid="bar-chart">{JSON.stringify(data)}</pre>,
}));

// Radix Select needs pointer APIs jsdom lacks.
jest.mock('@/components/ui/select', () => ({
  Select: ({ value, onValueChange, children }: { value: string; onValueChange: (v: string) => void; children: React.ReactNode }) => (
    <select aria-label="Time range" value={value} onChange={(e) => onValueChange(e.target.value)}>
      {children}
    </select>
  ),
  SelectTrigger: () => null,
  SelectValue: () => null,
  SelectContent: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  SelectItem: ({ value, children }: { value: string; children: React.ReactNode }) => <option value={value}>{children}</option>,
}));

// Radix Tabs mounts only the active panel; render every panel so the alerts
// list is reachable without driving the tab strip.
jest.mock('@/components/ui/tabs', () => ({
  Tabs: ({ value, children }: { value: string; children: React.ReactNode }) => (
    <div data-testid="tabs" data-value={value}>{children}</div>
  ),
  TabsList: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  TabsTrigger: ({ children }: { children: React.ReactNode }) => <button type="button">{children}</button>,
  TabsContent: ({ value, children }: { value: string; children: React.ReactNode }) => (
    <section data-testid={`tab-${value}`}>{children}</section>
  ),
}));

interface ServerData {
  metrics?: unknown;
  points?: unknown[];
  vms?: unknown[];
  vmPageSize?: number;
  vmStatus?: number;
  alerts?: unknown[];
}

function mockReads({ metrics = {}, points = [], vms = [], vmPageSize = 1000, vmStatus = 200, alerts = [] }: ServerData) {
  const fetchMock = jest.fn((input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes('/monitoring/metrics?timeRange=')) {
      return jsonResponse(200, { history: { points } });
    }
    if (url.includes('/monitoring/metrics')) return jsonResponse(200, metrics);
    if (url.includes('/monitoring/vms')) {
      const offset = Number(new URL(url, 'http://localhost').searchParams.get('offset'));
      const end = offset + vmPageSize;
      return jsonResponse(vmStatus, { vms: vms.slice(offset, end), limit: vmPageSize, offset, has_more: end < vms.length });
    }
    return jsonResponse(200, alerts);
  });
  global.fetch = fetchMock as unknown as typeof fetch;
  return fetchMock;
}

// The history chart is the Line with one dataset per metric; sparklines have one.
const historyChart = () =>
  screen
    .getAllByTestId('line-chart')
    .map((el) => JSON.parse(el.textContent ?? '') as { labels: string[]; datasets: { label: string; data: (number | null)[] }[] })
    .find((chart) => chart.datasets.length === 4);

// The value shown beside a label of the "Average Resource Usage" card.
const averageOf = (label: string) =>
  within(screen.getByTestId('tab-vms')).getByText(label, { selector: 'span' }).nextElementSibling?.textContent;

const ALERT_ID = 'b5f1c7e2-0000-4000-8000-000000000001';

const storedAlert = (acknowledged: boolean) => ({
  id: ALERT_ID,
  type: 'security_alert',
  data: {
    severity: 'high',
    title: 'Host CPU above 90%',
    description: 'cpu at 97.0% for 3 consecutive samples (threshold 90%)',
    source: 'host:node-a',
    status: 'firing',
  },
  timestamp: '2026-12-04T10:00:00Z',
  acknowledged,
  ...(acknowledged ? { acknowledged_by: 'user-1', acknowledged_at: '2026-12-04T10:05:00Z' } : {}),
});

// jsdom has no Response; the dashboard reads only ok, status, json and text.
const jsonResponse = (status: number, body: unknown) =>
  Promise.resolve({
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
    text: async () => JSON.stringify(body),
  });

function mockServer(ackStatus: number) {
  let acknowledged = false;
  const fetchMock = jest.fn((input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.includes('/monitoring/alerts/') && init?.method === 'POST') {
      if (ackStatus !== 200) {
        return jsonResponse(ackStatus, { error: 'insufficient permissions' });
      }
      acknowledged = true;
      return jsonResponse(200, storedAlert(true));
    }
    if (url.includes('/monitoring/alerts')) {
      return jsonResponse(200, [storedAlert(acknowledged)]);
    }
    if (url.includes('/monitoring/vms')) {
      return jsonResponse(200, { vms: [], limit: 100, offset: 0, has_more: false });
    }
    return jsonResponse(200, {});
  });
  global.fetch = fetchMock as unknown as typeof fetch;
  return fetchMock;
}

function renderDashboard() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <MonitoringDashboard />
    </QueryClientProvider>,
  );
}

describe('MonitoringDashboard alert acknowledgement', () => {
  beforeEach(() => {
    mockToast.mockClear();
    mockRole = 'operator';
  });

  it('offers no Acknowledge button to a viewer, who may not acknowledge', async () => {
    mockRole = 'viewer';
    const fetchMock = mockServer(200);
    renderDashboard();

    const alertsTab = screen.getByTestId('tab-alerts');
    await within(alertsTab).findByText('Host CPU above 90%');
    expect(within(alertsTab).getByText('firing')).toBeInTheDocument();
    expect(within(alertsTab).queryByRole('button', { name: 'Acknowledge' })).not.toBeInTheDocument();
    expect(fetchMock.mock.calls.some(([, init]) => (init as RequestInit | undefined)?.method === 'POST')).toBe(false);
  });

  it('posts the acknowledgement, refetches and shows the alert as acknowledged', async () => {
    const fetchMock = mockServer(200);
    renderDashboard();

    const alertsTab = screen.getByTestId('tab-alerts');
    await within(alertsTab).findByText('Host CPU above 90%');
    expect(within(alertsTab).getByText('firing')).toBeInTheDocument();

    await userEvent.click(within(alertsTab).getByRole('button', { name: 'Acknowledge' }));

    await waitFor(() => expect(within(alertsTab).getByText('acknowledged')).toBeInTheDocument());
    expect(within(alertsTab).queryByRole('button', { name: 'Acknowledge' })).not.toBeInTheDocument();

    const ackCall = fetchMock.mock.calls.find(
      ([, init]) => (init as RequestInit | undefined)?.method === 'POST',
    );
    expect(String(ackCall?.[0])).toContain(`/api/v1/monitoring/alerts/${ALERT_ID}/acknowledge`);
    expect((ackCall?.[1] as RequestInit).headers).toEqual({ Authorization: 'Bearer test-token' });
    expect(mockToast).toHaveBeenCalledWith(expect.objectContaining({ title: 'Alert Acknowledged' }));
  });

  it('shows the server message when the acknowledgement is refused', async () => {
    mockServer(403);
    renderDashboard();

    const alertsTab = screen.getByTestId('tab-alerts');
    await within(alertsTab).findByText('Host CPU above 90%');
    await userEvent.click(within(alertsTab).getByRole('button', { name: 'Acknowledge' }));

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith(
        expect.objectContaining({
          title: 'Acknowledge Failed',
          description: 'insufficient permissions',
          variant: 'destructive',
        }),
      ),
    );
    expect(within(alertsTab).getByText('firing')).toBeInTheDocument();
  });
});

describe('MonitoringDashboard data', () => {
  beforeEach(() => {
    mockRole = 'operator';
  });

  it('shows no NaN or undefined when the server sends only what it has', async () => {
    mockReads({
      metrics: { currentCpuUsage: null, currentMemoryUsage: null, currentDiskUsage: null, currentNetworkUsage: null },
      vms: [
        { vmId: 'a', name: 'unsampled', status: 'running' },
        { vmId: 'b', name: 'web', status: 'running', cpuUsage: 40 },
        { vmId: 'c', name: 'halted', status: 'stopped', cpuUsage: 90, memoryUsage: 80 },
      ],
    });
    renderDashboard();

    const vmsTab = screen.getByTestId('tab-vms');
    await within(vmsTab).findByText('unsampled');
    expect(document.body.textContent).not.toMatch(/NaN|undefined/);
    for (const gone of ['Disk', 'Network', 'IOPS']) {
      expect(within(vmsTab).queryByRole('columnheader', { name: gone })).not.toBeInTheDocument();
    }
    // Averages cover the values running VMs actually have.
    expect(averageOf('CPU')).toBe('40%');
    expect(averageOf('Memory')).toBe('N/A');
    // A stopped VM's last sample is not current usage.
    const halted = within(vmsTab).getByRole('row', { name: /halted/ });
    expect(within(halted).getAllByText('N/A')).toHaveLength(2);
    expect(await screen.findByText('No samples recorded in this time range.')).toBeInTheDocument();
  });

  it('reads every page of VMs, counting once a VM the list shifted onto the next page', async () => {
    const vm = (vmId: string, cpuUsage: number) => ({ vmId, name: `vm-${vmId}`, status: 'running', cpuUsage });
    // 'b' is served twice, as when a VM is created between the two requests.
    const fetchMock = mockReads({ vms: [vm('a', 10), vm('b', 20), vm('b', 20), vm('c', 60)], vmPageSize: 2 });
    renderDashboard();

    const vmsTab = screen.getByTestId('tab-vms');
    await within(vmsTab).findByText('vm-c');
    expect(within(vmsTab).getAllByRole('row', { name: /vm-/ })).toHaveLength(3);
    expect(within(vmsTab).getByText('Total VMs').previousElementSibling?.textContent).toBe('3');
    expect(averageOf('CPU')).toBe('30%');
    const vmReads = fetchMock.mock.calls.map(([input]) => String(input)).filter((u) => u.includes('/monitoring/vms'));
    expect(vmReads).toEqual([expect.stringContaining('offset=0'), expect.stringContaining('offset=2')]);
  });

  it('says the VM list failed to load rather than that there are no VMs', async () => {
    mockReads({ vmStatus: 500 });
    renderDashboard();

    const vmsTab = screen.getByTestId('tab-vms');
    expect(await within(vmsTab).findByText('Failed to load virtual machines.')).toBeInTheDocument();
    expect(within(vmsTab).getByText('Total VMs').previousElementSibling?.textContent).toBe('—');
  });

  it('charts the stored history of the selected time range, with network in MiB/s', async () => {
    const fetchMock = mockReads({
      metrics: { currentNetworkUsage: 1.5 },
      points: [
        { timestamp: '2027-01-01T10:00:00Z', cpuUsage: null, memoryUsage: null, diskUsage: null, networkUsage: null },
        { timestamp: '2027-01-01T10:01:00Z', cpuUsage: 12.5, memoryUsage: 40, diskUsage: 55, networkUsage: 0.25 },
      ],
    });
    renderDashboard();

    await waitFor(() => expect(historyChart()).toBeDefined());
    expect(historyChart()?.labels).toHaveLength(2);
    expect(historyChart()?.datasets.map((d) => [d.label, d.data])).toEqual([
      ['CPU Usage (%)', [null, 12.5]],
      ['Memory Usage (%)', [null, 40]],
      ['Disk Usage (%)', [null, 55]],
      ['Network (MiB/s)', [null, 0.25]],
    ]);
    expect(await screen.findByText('1.50 MiB/s')).toBeInTheDocument();

    const urls = () => fetchMock.mock.calls.map(([input]) => String(input));
    expect(urls().some((u) => u.endsWith('/monitoring/metrics?timeRange=3600'))).toBe(true);
    await userEvent.selectOptions(screen.getByRole('combobox', { name: 'Time range' }), '24h');
    await waitFor(() => expect(urls().some((u) => u.endsWith('/monitoring/metrics?timeRange=86400'))).toBe(true));
  });

  it('builds the alert timeline from the alerts raised in the range', async () => {
    const raised = (id: string, severity: string, minutesAgo: number, status = 'firing') => ({
      id,
      type: 'security_alert',
      data: { severity, title: id, status },
      timestamp: new Date(Date.now() - minutesAgo * 60_000).toISOString(),
    });
    mockReads({
      alerts: [
        raised('now', 'critical', 1),
        raised('half-hour', 'high', 32),
        raised('cleared', 'high', 10, 'resolved'),
        raised('yesterday', 'medium', 24 * 60),
      ],
    });
    renderDashboard();

    await within(screen.getByTestId('tab-alerts')).findByText('now');
    const chart = JSON.parse(screen.getByTestId('bar-chart').textContent ?? '') as {
      datasets: { label: string; data: number[] }[];
    };
    // Twelve five-minute buckets over the last hour, newest last.
    const at = (index: number) => Array.from({ length: 12 }, (_, i) => (i === index ? 1 : 0));
    const none = Array.from({ length: 12 }, () => 0);
    expect(chart.datasets.map((d) => [d.label, d.data])).toEqual([
      ['Critical', at(11)],
      ['Error', at(5)],
      ['Warning', none],
      ['Info', none],
    ]);
  });

  it('links its actions to the pages that perform them and switches tabs', async () => {
    mockReads({});
    renderDashboard();

    expect(screen.getByRole('link', { name: 'Provision New VM' })).toHaveAttribute('href', '/vms');
    expect(screen.getByRole('link', { name: 'Storage Management' })).toHaveAttribute('href', '/storage');
    expect(screen.queryByText('System Diagnostics')).not.toBeInTheDocument();
    expect(screen.queryByText('Predictive Insights')).not.toBeInTheDocument();

    // The first "View Details" is the Virtual Machines card.
    await userEvent.click(screen.getAllByRole('button', { name: 'View Details' })[0] as HTMLElement);
    expect(screen.getByTestId('tabs')).toHaveAttribute('data-value', 'vms');
  });
});

describe('MonitoringDashboard reads', () => {
  // The monitoring routes sit behind requireAuth: a read without the bearer
  // token gets 401 and the page shows no metrics or VMs.
  it('sends the bearer token on the metrics, VM and alert reads', async () => {
    const fetchMock = mockServer(200);
    renderDashboard();

    await waitFor(() => {
      const paths = fetchMock.mock.calls.map(([input]) => String(input));
      expect(paths.some((p) => p.includes('/monitoring/metrics'))).toBe(true);
      expect(paths.some((p) => p.includes('/monitoring/vms'))).toBe(true);
      expect(paths.some((p) => p.includes('/monitoring/alerts'))).toBe(true);
    });
    for (const [input, init] of fetchMock.mock.calls) {
      const url = String(input);
      if (!/\/monitoring\/(metrics|vms|alerts)/.test(url)) continue;
      expect([url, (init as RequestInit | undefined)?.headers]).toEqual([
        url,
        expect.objectContaining({ Authorization: 'Bearer test-token' }),
      ]);
    }
  });
});
