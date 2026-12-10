import { render, screen } from '@testing-library/react';
import { axe, toHaveNoViolations } from 'jest-axe';

import SecurityComplianceDashboard from '@/components/security/SecurityComplianceDashboard';
import { SECURITY_ADMIN_ONLY } from '@/lib/api/security';

expect.extend(toHaveNoViolations);

let mockRole = 'viewer';

jest.mock('@/lib/auth', () => {
  const authService = {
    getToken: () => 'test-token',
    getCurrentUser: () => ({ role: mockRole, roles: [] }),
  };
  return { __esModule: true, default: authService, authService };
});

// One stable toast function, like the real module: a new jest.fn() per
// render would re-run every effect that lists toast as a dependency.
jest.mock('@/components/ui/use-toast', () => {
  const toast = jest.fn();
  return { useToast: () => ({ toast }) };
});

// No sockets in jsdom; the live security channel is not what these tests cover.
jest.mock('react-use-websocket', () => ({
  __esModule: true,
  default: () => ({ lastMessage: null }),
}));

// Charts need a laid-out canvas that jsdom does not have; they are not what
// these tests cover.
jest.mock('recharts', () => {
  const Stub = ({ children }: { children?: React.ReactNode }) => <>{children}</>;
  return new Proxy({}, { get: () => Stub });
});

function jsonResponse(payload: unknown): Response {
  return { ok: true, status: 200, json: async () => payload, text: async () => JSON.stringify(payload) } as Response;
}

function serveFetch(urls: string[]) {
  return jest.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    urls.push(url);
    if (url.includes('/api/security/events')) return jsonResponse({ events: [], total: 0 });
    if (url.endsWith('/api/security/threats')) return jsonResponse({ threats: [] });
    if (url.endsWith('/api/security/vulnerabilities')) return jsonResponse({ summary: {} });
    if (url.endsWith('/api/security/compliance')) return jsonResponse({ compliance_score: 80, frameworks: [] });
    return jsonResponse({});
  }) as unknown as typeof fetch;
}

describe('SecurityComplianceDashboard role gating', () => {
  let urls: string[];

  beforeEach(() => {
    urls = [];
    global.fetch = serveFetch(urls);
  });

  it('requests nothing for a viewer and explains that the page is for administrators', async () => {
    mockRole = 'viewer';
    const { container } = render(<SecurityComplianceDashboard />);

    expect(screen.getByText('Administrators only')).toBeInTheDocument();
    expect(screen.getByText(SECURITY_ADMIN_ONLY)).toBeInTheDocument();
    expect(screen.queryByText('Loading security dashboard...')).not.toBeInTheDocument();
    // render() flushes effects, so any request would already be recorded.
    expect(urls).toEqual([]);
    expect(await axe(container)).toHaveNoViolations();
  });

  it('loads events, compliance, vulnerabilities and metrics for an admin', async () => {
    mockRole = 'admin';
    render(<SecurityComplianceDashboard />);

    expect(await screen.findByRole('heading', { name: 'Security & Compliance' })).toBeInTheDocument();
    expect(urls).toEqual(
      expect.arrayContaining([
        expect.stringMatching(/\/api\/security\/events\?/),
        expect.stringMatching(/\/api\/security\/compliance$/),
        expect.stringMatching(/\/api\/security\/vulnerabilities$/),
        expect.stringMatching(/\/api\/security\/threats$/),
      ]),
    );
    expect(screen.queryByText('Administrators only')).not.toBeInTheDocument();
  });
});
