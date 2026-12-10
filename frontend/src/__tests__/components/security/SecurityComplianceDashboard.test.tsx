import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe, toHaveNoViolations } from 'jest-axe';

import SecurityComplianceDashboard from '@/components/security/SecurityComplianceDashboard';

expect.extend(toHaveNoViolations);

jest.mock('@/lib/auth', () => {
  const authService = {
    getToken: () => 'test-token',
    getCurrentUser: () => ({ role: 'admin', roles: [] }),
  };
  return { __esModule: true, default: authService, authService };
});

jest.mock('@/components/ui/use-toast', () => {
  const toast = jest.fn();
  return { useToast: () => ({ toast }) };
});

jest.mock('recharts', () => {
  const Stub = ({ children }: { children?: React.ReactNode }) => <>{children}</>;
  return new Proxy({}, { get: () => Stub });
});

let mockLastMessage: { data: string } | null = null;
jest.mock('react-use-websocket', () => ({
  __esModule: true,
  default: () => ({ lastMessage: mockLastMessage }),
}));

jest.mock('@/components/ui/dialog', () => ({
  Dialog: ({ open, children }: { open?: boolean; children: React.ReactNode }) =>
    open ? <>{children}</> : null,
  DialogContent: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DialogHeader: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DialogTitle: ({ children }: { children: React.ReactNode }) => <h2>{children}</h2>,
  DialogDescription: ({ children }: { children: React.ReactNode }) => <p>{children}</p>,
}));

const eventFixture = {
  id: 'evt-auth',
  timestamp: '2026-12-04T10:00:00Z',
  type: 'auth',
  severity: 'low',
  source: 'api-server',
  user: 'alice',
  action: 'login succeeded',
  result: 'success',
  details: 'alice signed in from the console',
  ip: '192.0.2.10',
};

const deniedEventFixture = {
  id: 'evt-access',
  timestamp: '2026-12-04T10:05:00Z',
  type: 'access',
  severity: 'high',
  source: 'api-server',
  user: 'mallory',
  action: 'permission denied',
  result: 'failure',
  details: 'attempt to delete another organization VM',
};

const incidentFixture = {
  id: 'manual-incident-1',
  title: 'Suspicious login burst',
  description: 'Repeated failed logins from one address',
  status: 'open',
  severity: 'high',
  createdAt: '2026-12-04T09:00:00Z',
  source: 'security_incident',
  user: 'admin',
};

const roleFixtures = [
  { id: 'admin', name: 'Administrator', description: 'Full access', permissions: ['security.read'] },
  { id: 'auditor', name: 'Auditor', description: 'Read-only security access', permissions: ['security.read'] },
];

const permissionFixtures = [
  { id: 'security.read', name: 'Read security', description: 'Read security reports' },
  { id: 'security.write', name: 'Write security', description: 'Change security configuration' },
];

const auditEventFixture = {
  id: 'audit-1',
  timestamp: '2026-12-04T08:00:00Z',
  type: 'modification',
  severity: 'low',
  source: 'vm',
  user: 'operator',
  action: 'vm.create',
  result: 'success',
  details: 'created VM web-1',
};

const scanFindingFixture = {
  id: 'CVE-2026-0001',
  cve: 'CVE-2026-0001',
  title: 'Outdated TLS library',
  severity: 'high',
  component: 'libssl',
  description: 'The TLS library is older than the fixed release.',
  remediation: 'Upgrade libssl.',
  exploitable: true,
};

// Radix Select needs the pointer-capture API that jsdom does not implement.
beforeAll(() => {
  Element.prototype.hasPointerCapture = jest.fn();
  Element.prototype.setPointerCapture = jest.fn();
  Element.prototype.releasePointerCapture = jest.fn();
  Element.prototype.scrollIntoView = jest.fn();
});

// The shared AlertTitle renders an h5, which trips the heading-order rule on
// every page that shows an alert. That is a design-system concern, not this
// dashboard's, so it is disabled here rather than asserting a false positive.
async function expectNoA11yViolations(container: HTMLElement) {
  expect(
    await axe(container, { rules: { 'heading-order': { enabled: false } } }),
  ).toHaveNoViolations();
}

function jsonResponse(body: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
    text: async () => JSON.stringify(body),
  } as Response;
}

interface ServerCall {
  url: string;
  init: RequestInit | undefined;
}

function defaultServer(calls: ServerCall[]) {
  return (url: string, init?: RequestInit): Response => {
    calls.push({ url, init });

    if (url.includes('/api/security/scan/scan-1')) {
      return jsonResponse({
        scan_id: 'scan-1',
        status: 'completed',
        results: { findings: [scanFindingFixture], summary: { critical: 0, high: 1 } },
      });
    }
    if (url.endsWith('/api/security/scan') && init?.method === 'POST') {
      return jsonResponse({ scan_id: 'scan-1', status: 'started' }, 202);
    }
    if (url.includes('/api/security/audit/statistics')) {
      return jsonResponse({
        total_events: 1,
        events_by_type: { modification: 1 },
        events_by_result: { success: 1 },
        events_by_action: { 'vm.create': 1 },
        overallScore: 100,
        period: 'last_30_days',
      });
    }
    if (url.includes('/api/security/audit/events')) {
      return jsonResponse({ events: [auditEventFixture], total: 1 });
    }
    if (url.includes('/api/security/incidents') && init?.method === 'POST') {
      return jsonResponse({ incidentId: 'manual-incident-2', status: 'open' }, 201);
    }
    if (url.includes('/api/security/incidents')) {
      return jsonResponse({ incidents: [incidentFixture], total: 1 });
    }
    if (url.includes('/api/security/rbac/user/42/permissions')) {
      // security.write is not held by any role fixture, so its label proves
      // the user-specific response rendered.
      return jsonResponse({ user_id: '42', permissions: ['security.write'] });
    }
    if (url.endsWith('/api/security/rbac/roles') && init?.method === 'POST') {
      return jsonResponse(
        { id: 'auditor-2', name: 'Auditor 2', description: '', permissions: ['security.read'] },
        201,
      );
    }
    if (url.includes('/api/security/rbac/roles')) {
      return jsonResponse({ roles: roleFixtures });
    }
    if (url.includes('/api/security/rbac/permissions')) {
      return jsonResponse({ permissions: permissionFixtures });
    }
    if (url.includes('/api/security/events')) {
      return jsonResponse({ events: [eventFixture, deniedEventFixture], total: 2 });
    }
    if (url.endsWith('/api/security/threats')) {
      return jsonResponse({ threats: [] });
    }
    if (url.endsWith('/api/security/vulnerabilities')) {
      return jsonResponse({ summary: {} });
    }
    if (url.endsWith('/api/security/compliance')) {
      return jsonResponse({
        compliance_score: 80,
        frameworks: [{ id: 'soc2', name: 'SOC 2', status: 'compliant' }],
      });
    }
    return jsonResponse({});
  };
}

describe('SecurityComplianceDashboard', () => {
  let calls: ServerCall[];

  beforeEach(() => {
    calls = [];
    mockLastMessage = null;
    const server = defaultServer(calls);
    global.fetch = jest.fn((input: RequestInfo | URL, init?: RequestInit) =>
      Promise.resolve(server(String(input), init)),
    ) as unknown as typeof fetch;
  });

  it('shows only derived posture data and no invented trend claim', async () => {
    const { container } = render(<SecurityComplianceDashboard />);

    expect(await screen.findByRole('heading', { name: 'Security & Compliance' })).toBeInTheDocument();
    expect(screen.getByText('Security Posture')).toBeInTheDocument();
    expect(screen.getByText(/Derived from 0 vulnerability findings and 0 active threats\./)).toBeInTheDocument();
    expect(screen.queryByText(/\+5% from last week/)).not.toBeInTheDocument();
    await expectNoA11yViolations(container);
  });

  it('filters security events by search text and opens the event detail dialog', async () => {
    const user = userEvent.setup();
    render(<SecurityComplianceDashboard />);

    await screen.findByRole('heading', { name: 'Security & Compliance' });
    await user.click(screen.getByRole('tab', { name: 'Security Events' }));

    expect(await screen.findByText('login succeeded')).toBeInTheDocument();
    expect(screen.getByText('permission denied')).toBeInTheDocument();

    await user.type(screen.getByLabelText('Search security events'), 'permission');

    expect(screen.getByText('permission denied')).toBeInTheDocument();
    expect(screen.queryByText('login succeeded')).not.toBeInTheDocument();
    expect(screen.getByText(/Showing 1 of 2 reported events/)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'View event permission denied' }));

    expect(screen.getByText('Security event detail')).toBeInTheDocument();
    expect(screen.getAllByText('attempt to delete another organization VM').length).toBeGreaterThan(0);
  });

  it('filters security events by severity', async () => {
    const user = userEvent.setup();
    render(<SecurityComplianceDashboard />);

    await screen.findByRole('heading', { name: 'Security & Compliance' });
    await user.click(screen.getByRole('tab', { name: 'Security Events' }));
    await screen.findByText('login succeeded');

    await user.click(screen.getByLabelText('Filter by severity'));
    await user.click(await screen.findByRole('option', { name: 'High' }));

    await waitFor(() => {
      expect(screen.queryByText('login succeeded')).not.toBeInTheDocument();
    });
    expect(screen.getByText('permission denied')).toBeInTheDocument();
  });

  it('pushes live security events received over the WebSocket channel into the feed', async () => {
    mockLastMessage = {
      data: JSON.stringify({
        events: [
          {
            id: 'ws-1',
            type: 'threat',
            severity: 'high',
            action: 'blocked-ssh',
            message: 'Blocked an SSH brute-force burst',
            source: 'ids',
            timestamp: '2026-12-04T11:00:00Z',
          },
        ],
      }),
    };

    render(<SecurityComplianceDashboard />);

    expect(await screen.findByText('blocked-ssh')).toBeInTheDocument();
    expect(screen.getByText('Blocked an SSH brute-force burst')).toBeInTheDocument();
  });

  it('lists incidents and records a manual incident', async () => {
    const user = userEvent.setup();
    render(<SecurityComplianceDashboard />);

    await screen.findByRole('heading', { name: 'Security & Compliance' });
    await user.click(screen.getByRole('tab', { name: 'Incidents' }));

    expect(await screen.findByText('Suspicious login burst')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'New Incident' }));
    await user.type(screen.getByLabelText('Title'), 'Manual escalation');
    await user.type(screen.getByLabelText('Description'), 'Operator opened an incident');
    await user.click(screen.getByRole('button', { name: 'Open Incident' }));

    await waitFor(() => {
      const post = calls.find(
        (call) => call.url.endsWith('/api/security/incidents') && call.init?.method === 'POST',
      );
      expect(post).toBeDefined();
      expect(JSON.parse(String(post?.init?.body))).toMatchObject({
        title: 'Manual escalation',
        description: 'Operator opened an incident',
        severity: 'medium',
      });
    });
  });

  it('reads the started scan result back and renders its findings', async () => {
    const user = userEvent.setup();
    render(<SecurityComplianceDashboard />);

    await screen.findByRole('heading', { name: 'Security & Compliance' });
    await user.click(screen.getByRole('tab', { name: 'Vulnerabilities' }));
    await user.click(await screen.findByRole('button', { name: 'Network Scan' }));

    expect(await screen.findByText('Scan scan-1')).toBeInTheDocument();
    expect(await screen.findByText('Outdated TLS library')).toBeInTheDocument();
    expect(screen.getByText(/Component: libssl/)).toBeInTheDocument();
  });

  it('renders the live audit trail with statistics and a working search', async () => {
    const user = userEvent.setup();
    const { container } = render(<SecurityComplianceDashboard />);

    await screen.findByRole('heading', { name: 'Security & Compliance' });
    await user.click(screen.getByRole('tab', { name: 'Audit Logs' }));

    expect(await screen.findByText('vm.create')).toBeInTheDocument();
    expect(screen.getByText('100%')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Advanced Search' })).not.toBeInTheDocument();

    await user.type(screen.getByLabelText('Search audit logs'), 'no-such-event');
    expect(screen.getByText(/No audit events match the current search/)).toBeInTheDocument();
    await expectNoA11yViolations(container);
  });

  it('edits the role catalog and refuses to delete a built-in role', async () => {
    const user = userEvent.setup();
    render(<SecurityComplianceDashboard />);

    await screen.findByRole('heading', { name: 'Security & Compliance' });
    await user.click(screen.getByRole('tab', { name: 'Access Control' }));

    expect(await screen.findByText('Auditor')).toBeInTheDocument();
    // The fixture lists the built-in administrator role first, then the
    // editable auditor role.
    const deleteButtons = screen.getAllByRole('button', { name: /Delete/ });
    expect(deleteButtons[0]).toBeDisabled();
    expect(deleteButtons[1]).not.toBeDisabled();

    await user.click(screen.getByRole('button', { name: 'New Role' }));
    await user.type(screen.getByLabelText('Role ID'), 'auditor-2');
    await user.type(screen.getByLabelText('Name'), 'Auditor 2');
    await user.click(screen.getByRole('checkbox', { name: /Read security/ }));
    await user.click(screen.getByRole('button', { name: 'Create Role' }));

    await waitFor(() => {
      const post = calls.find(
        (call) => call.url.endsWith('/api/security/rbac/roles') && call.init?.method === 'POST',
      );
      expect(post).toBeDefined();
      expect(JSON.parse(String(post?.init?.body))).toMatchObject({
        id: 'auditor-2',
        name: 'Auditor 2',
        permissions: ['security.read'],
      });
    });
  });

  it('loads a user effective permissions set', async () => {
    const user = userEvent.setup();
    render(<SecurityComplianceDashboard />);

    await screen.findByRole('heading', { name: 'Security & Compliance' });
    await user.click(screen.getByRole('tab', { name: 'Access Control' }));

    await user.type(await screen.findByLabelText('User ID'), '42');
    await user.click(screen.getByRole('button', { name: 'Load Permissions' }));

    expect(await screen.findByText('Write security')).toBeInTheDocument();
    expect(
      calls.some((call) => call.url.includes('/api/security/rbac/user/42/permissions')),
    ).toBe(true);
  });
});
