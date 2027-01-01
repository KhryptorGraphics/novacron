import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';

import AdminPage from '@/app/admin/page';

jest.mock('next/link', () => ({
  __esModule: true,
  default: ({
    href,
    children,
    ...props
  }: { href: string; children: React.ReactNode } & React.AnchorHTMLAttributes<HTMLAnchorElement>) => (
    <a href={href} {...props}>
      {children}
    </a>
  ),
}));

jest.mock('@/components/accessibility/a11y-components', () => ({
  SkipToMain: () => <div data-testid="skip-to-main" />,
}));

jest.mock('@/components/error-boundary', () => ({
  ErrorBoundary: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

jest.mock('@/components/theme/theme-toggle', () => ({
  ThemeToggle: () => <div data-testid="theme-toggle" />,
}));

jest.mock('@/components/ui/mobile-navigation', () => ({
  MobileNavigation: () => <div data-testid="mobile-navigation" />,
  DesktopSidebar: () => <div data-testid="desktop-sidebar" />,
}));

jest.mock('@/components/ui/loading-states', () => ({
  RefreshIndicator: ({ onRefresh }: { onRefresh?: () => void }) => (
    <button type="button" onClick={() => onRefresh?.()}>
      Refresh
    </button>
  ),
}));

jest.mock('@/components/ui/progressive-disclosure', () => ({
  LazyTabs: ({ tabs }: { tabs: Array<{ label: string; content: React.ReactNode }> }) => (
    <div>
      {tabs.map((tab) => (
        <div key={tab.label}>
          <span>{tab.label}</span>
          {tab.content}
        </div>
      ))}
    </div>
  ),
}));

jest.mock('@/components/security/SecurityComplianceDashboard', () => ({
  __esModule: true,
  default: () => <div data-testid="security-dashboard">security-dashboard</div>,
}));

jest.mock('@/components/admin/RolePermissionManager', () => ({
  __esModule: true,
  default: () => <div data-testid="role-permission-manager">role-permission-manager</div>,
}));

jest.mock('@/components/admin/WorkUnitsPanel', () => ({
  __esModule: true,
  default: () => <div data-testid="work-units-panel" />,
}));

jest.mock('@/components/admin/NodeMaintenancePanel', () => ({
  __esModule: true,
  default: () => <div data-testid="nodes-panel" />,
}));

jest.mock('@/components/admin/BackupsInventoryPanel', () => ({
  __esModule: true,
  default: () => <div data-testid="backups-panel" />,
}));

jest.mock('@/components/admin/OrchestrationPanel', () => ({
  __esModule: true,
  default: () => <div data-testid="orchestration-panel" />,
}));

jest.mock('@/components/admin/LogsViewerPanel', () => ({
  __esModule: true,
  default: () => <div data-testid="logs-panel" />,
}));

jest.mock('@/hooks/useAuth', () => ({
  useAuth: () => ({
    user: {
      email: 'admin@example.com',
      role: 'admin',
      roles: ['admin'],
    },
    logout: jest.fn(),
  }),
}));

// One stable toast function, like the real module: a new jest.fn() per
// render would re-run every effect that lists toast as a dependency.
jest.mock('@/components/ui/use-toast', () => {
  const toast = jest.fn();
  return { useToast: () => ({ toast }) };
});

jest.mock('@/lib/auth', () => ({
  authService: {
    getToken: jest.fn(() => 'test-token'),
  },
}));

jest.mock('@/lib/api/security', () => ({
  securityAPI: {
    getAuditTrail: jest.fn().mockResolvedValue({ events: [] }),
    exportSecurityReport: jest.fn().mockResolvedValue(undefined),
  },
}));

const alertFixtures = [
  {
    id: 'alert-1',
    type: 'security_alert',
    data: { severity: 'high', title: 'Host CPU above 90%' },
    timestamp: '2026-12-10T10:00:00Z',
    acknowledged: false,
  },
  {
    id: 'alert-2',
    type: 'security_alert',
    data: { severity: 'low', title: 'Old alert' },
    timestamp: '2026-12-09T10:00:00Z',
    acknowledged: true,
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

function renderAdmin() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <AdminPage />
    </QueryClientProvider>,
  );
}

describe('AdminPage', () => {
  it('renders the admin tabs including the operations panels', async () => {
    global.fetch = jest.fn(async () => jsonResponse([])) as unknown as typeof fetch;

    renderAdmin();
    // The audit panel loads asynchronously; settle it before asserting.
    await screen.findByText(/No audit events available/);

    expect(screen.getByText('Security')).toBeInTheDocument();
    expect(screen.getByText('Roles & Permissions')).toBeInTheDocument();
    expect(screen.getByText('Audit')).toBeInTheDocument();
    expect(screen.getByText('Work Units')).toBeInTheDocument();
    expect(screen.getByText('Nodes')).toBeInTheDocument();
    expect(screen.getByText('Backups')).toBeInTheDocument();
    expect(screen.getByText('Logs')).toBeInTheDocument();
    expect(screen.getByText('Orchestration')).toBeInTheDocument();
    expect(screen.getByTestId('orchestration-panel')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Marketplace' })).toHaveAttribute(
      'href',
      '/admin/marketplace',
    );
    expect(screen.queryByText('Overview')).not.toBeInTheDocument();
    expect(screen.getByTestId('security-dashboard')).toBeInTheDocument();
    expect(screen.getByTestId('role-permission-manager')).toBeInTheDocument();
    expect(screen.getByTestId('work-units-panel')).toBeInTheDocument();
  });

  it('shows the unacknowledged alert count on the bell and links to monitoring', async () => {
    global.fetch = jest.fn(async () => jsonResponse(alertFixtures)) as unknown as typeof fetch;

    renderAdmin();
    await screen.findByText(/No audit events available/);

    const badge = await screen.findByTestId('alert-badge');
    expect(badge).toHaveTextContent('1');
    expect(screen.getByRole('link', { name: '1 unacknowledged alerts' })).toHaveAttribute(
      'href',
      '/monitoring',
    );
  });

  it('hides the badge when every alert is acknowledged', async () => {
    global.fetch = jest.fn(async () =>
      jsonResponse(alertFixtures.map((alert) => ({ ...alert, acknowledged: true }))),
    ) as unknown as typeof fetch;

    renderAdmin();
    await screen.findByText(/No audit events available/);

    await waitFor(() => expect(global.fetch).toHaveBeenCalled());
    expect(screen.queryByTestId('alert-badge')).not.toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Alerts' })).toBeInTheDocument();
  });

  it('refetches the active data when Refresh is pressed', async () => {
    const fetchMock = jest.fn(async () => jsonResponse(alertFixtures));
    global.fetch = fetchMock as unknown as typeof fetch;

    renderAdmin();
    await screen.findByText(/No audit events available/);

    await screen.findByTestId('alert-badge');
    const initialCalls = fetchMock.mock.calls.length;

    await userEvent.click(screen.getByRole('button', { name: 'Refresh' }));

    await waitFor(() => expect(fetchMock.mock.calls.length).toBeGreaterThan(initialCalls));
  });
});
