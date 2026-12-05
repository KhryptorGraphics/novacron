import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';

import MonitoringDashboard from '@/components/monitoring/MonitoringDashboard';

const mockToast = jest.fn();
jest.mock('@/components/ui/use-toast', () => ({
  useToast: () => ({ toast: mockToast }),
}));

jest.mock('@/lib/auth', () => ({
  authService: { getToken: jest.fn(() => 'test-token') },
}));

// No sockets or canvases in jsdom: the dashboard's charts and live channels
// are not what these tests cover.
jest.mock('react-use-websocket', () => ({
  __esModule: true,
  default: () => ({ lastMessage: null }),
}));
jest.mock('react-chartjs-2', () => ({
  Line: () => null,
  Bar: () => null,
  Doughnut: () => null,
}));
jest.mock('@/components/visualizations', () => ({
  HeatmapChart: () => null,
  NetworkTopology: () => null,
  PredictiveChart: () => null,
  ResourceTreemap: () => null,
  AlertCorrelation: () => null,
}));

// Radix Tabs mounts only the active panel; render every panel so the alerts
// list is reachable without driving the tab strip.
jest.mock('@/components/ui/tabs', () => ({
  Tabs: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  TabsList: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  TabsTrigger: ({ children }: { children: React.ReactNode }) => <button type="button">{children}</button>,
  TabsContent: ({ value, children }: { value: string; children: React.ReactNode }) => (
    <section data-testid={`tab-${value}`}>{children}</section>
  ),
}));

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
      return jsonResponse(200, []);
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
