import { render, screen, waitFor } from '@testing-library/react';

import UnifiedDashboard from '@/components/dashboard/UnifiedDashboard';
import { adminApi } from '@/lib/api/admin';
import { SECURITY_ADMIN_ONLY } from '@/lib/api/security';
import { VOLUMES_ADMIN_ONLY } from '@/hooks/useVolumes';

let mockRole = 'viewer';

jest.mock('@/lib/auth', () => {
  const authService = {
    getToken: () => 'test-token',
    getCurrentUser: () => ({ role: mockRole, roles: [] }),
  };
  return { __esModule: true, default: authService, authService };
});

jest.mock('@/hooks/useAuth', () => ({
  useAuth: () => ({ logout: jest.fn() }),
}));

jest.mock('@/components/theme/theme-toggle', () => ({
  ThemeToggle: () => null,
}));

// One stable toast function, like the real module: a new jest.fn() per
// render would re-run every effect that lists toast as a dependency.
jest.mock('@/components/ui/use-toast', () => {
  const toast = jest.fn();
  return { useToast: () => ({ toast }) };
});

jest.mock('@/lib/api/hooks/useVMs', () => ({
  useVMs: () => ({ items: [], isLoading: false, error: null }),
}));

jest.mock('@/lib/api/networks', () => ({
  networkApi: { listNetworks: jest.fn(async () => [{ id: 'net-1' }]) },
}));

jest.mock('@/lib/api/admin', () => ({
  adminApi: { users: { list: jest.fn(async () => ({ users: [], total: 7 })) } },
}));

function jsonResponse(payload: unknown): Response {
  return { ok: true, status: 200, json: async () => payload, text: async () => JSON.stringify(payload) } as Response;
}

// serveFetch answers the dashboard's fetch-based routes and records each URL.
function serveFetch(urls: string[]) {
  return jest.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    urls.push(url);
    if (url.includes('/monitoring/metrics')) {
      return jsonResponse({ currentCpuUsage: 12, currentMemoryUsage: 34, currentDiskUsage: 56, currentNetworkUsage: 1 });
    }
    if (url.endsWith('/api/security/threats')) return jsonResponse({ threats: [] });
    if (url.endsWith('/api/security/vulnerabilities')) return jsonResponse({ summary: {} });
    if (url.endsWith('/api/security/compliance')) return jsonResponse({ compliance_score: 91, frameworks: [] });
    if (url.endsWith('/graphql')) return jsonResponse({ data: { volumes: [] } });
    return jsonResponse({});
  }) as unknown as typeof fetch;
}

describe('UnifiedDashboard role gating', () => {
  let urls: string[];

  beforeEach(() => {
    urls = [];
    global.fetch = serveFetch(urls);
    (adminApi.users.list as jest.Mock).mockClear();
  });

  it('asks no admin-only API for a viewer and explains the restricted tiles', async () => {
    mockRole = 'viewer';
    render(<UnifiedDashboard />);

    await waitFor(() => expect(screen.getAllByText('12.0%').length).toBeGreaterThan(0));
    expect(await screen.findByText('1')).toBeInTheDocument();

    expect(urls.filter((u) => u.includes('/api/security/') || u.endsWith('/graphql'))).toEqual([]);
    expect(adminApi.users.list).not.toHaveBeenCalled();

    expect(screen.getByText(SECURITY_ADMIN_ONLY)).toBeInTheDocument();
    expect(screen.getByText(VOLUMES_ADMIN_ONLY)).toBeInTheDocument();
    expect(screen.getByText('User management is limited to administrators.')).toBeInTheDocument();
    expect(screen.queryByText('Loading security posture')).not.toBeInTheDocument();
    expect(screen.queryByText(/partially unavailable/i)).not.toBeInTheDocument();
    expect(screen.queryByText('…')).not.toBeInTheDocument();
  });

  it('still loads security, volumes and the user count for an admin', async () => {
    mockRole = 'admin';
    render(<UnifiedDashboard />);

    expect(await screen.findByText('91%')).toBeInTheDocument();
    expect(await screen.findByText('7')).toBeInTheDocument();

    expect(urls).toEqual(
      expect.arrayContaining([
        expect.stringMatching(/\/api\/security\/threats$/),
        expect.stringMatching(/\/api\/security\/vulnerabilities$/),
        expect.stringMatching(/\/api\/security\/compliance$/),
        expect.stringMatching(/\/graphql$/),
      ]),
    );
    expect(adminApi.users.list).toHaveBeenCalledTimes(1);
    expect(screen.getByText('0 volumes')).toBeInTheDocument();
    expect(screen.queryByText(SECURITY_ADMIN_ONLY)).not.toBeInTheDocument();
    expect(screen.queryByText('Admins only')).not.toBeInTheDocument();
  });
});
