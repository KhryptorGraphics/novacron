import { render, screen } from '@testing-library/react';

import AnalyticsPage from '@/app/analytics/page';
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

jest.mock('@/lib/api/hooks/useVMs', () => ({
  useVMs: () => ({ items: [], isLoading: false }),
}));

jest.mock('@/lib/api/networks', () => ({
  networkApi: { listNetworks: jest.fn(async () => []) },
}));

function jsonResponse(payload: unknown): Response {
  return { ok: true, status: 200, json: async () => payload, text: async () => JSON.stringify(payload) } as Response;
}

function serveFetch(urls: string[]) {
  return jest.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    urls.push(url);
    if (url.includes('/monitoring/metrics')) {
      return jsonResponse({ currentCpuUsage: 10, currentMemoryUsage: 20, currentDiskUsage: 30, currentNetworkUsage: 0 });
    }
    if (url.endsWith('/api/security/threats')) return jsonResponse({ threats: [{ id: 't1' }] });
    if (url.endsWith('/api/security/vulnerabilities')) return jsonResponse({ summary: {} });
    if (url.endsWith('/api/security/compliance')) return jsonResponse({ compliance_score: 100, frameworks: [] });
    if (url.endsWith('/graphql')) return jsonResponse({ data: { volumes: [] } });
    return jsonResponse({});
  }) as unknown as typeof fetch;
}

describe('AnalyticsPage role gating', () => {
  let urls: string[];
  let consoleError: jest.SpyInstance;

  beforeEach(() => {
    urls = [];
    global.fetch = serveFetch(urls);
    consoleError = jest.spyOn(console, 'error').mockImplementation(() => undefined);
  });

  afterEach(() => {
    consoleError.mockRestore();
  });

  it('asks no admin-only API for a viewer and explains the security and storage panels', async () => {
    mockRole = 'viewer';
    render(<AnalyticsPage />);

    expect(await screen.findByText('10.0%')).toBeInTheDocument();

    expect(urls.filter((u) => u.includes('/api/security/') || u.endsWith('/graphql'))).toEqual([]);
    expect(screen.getByText(SECURITY_ADMIN_ONLY)).toBeInTheDocument();
    expect(screen.getByText(VOLUMES_ADMIN_ONLY)).toBeInTheDocument();
    expect(screen.queryByText('Loading live security posture.')).not.toBeInTheDocument();
    expect(consoleError).not.toHaveBeenCalled();
  });

  it('loads the security posture for an admin', async () => {
    mockRole = 'admin';
    render(<AnalyticsPage />);

    expect(await screen.findByText('1 active threats.')).toBeInTheDocument();
    expect(urls).toEqual(expect.arrayContaining([expect.stringMatching(/\/api\/security\/threats$/)]));
    expect(screen.queryByText(SECURITY_ADMIN_ONLY)).not.toBeInTheDocument();
  });
});
