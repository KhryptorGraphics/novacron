import { TextDecoder, TextEncoder } from 'util';
import type { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import type { hydrateRoot, Root } from 'react-dom/client';
import type { act } from 'react';

// The server render has no signed-in user (it lives in browser storage); the
// browser has one. Each case renders HTML as the server would, then hydrates
// it as the browser would, and fails on any hydration mismatch (React #418).
let mockUser: { role: string; roles: string[] } | null = null;

jest.mock('@/lib/auth', () => {
  const authService = {
    getToken: () => 'test-token',
    getCurrentUser: () => mockUser,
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

jest.mock('next/navigation', () => ({
  useRouter: () => ({ replace: jest.fn(), push: jest.fn() }),
  usePathname: () => '/',
  useSearchParams: () => new URLSearchParams(),
}));

jest.mock('recharts', () => {
  const Stub = ({ children }: { children?: React.ReactNode }) => <>{children}</>;
  return new Proxy({}, { get: () => Stub });
});

type Isolated = {
  renderToString: (element: React.ReactElement) => string;
  hydrateRoot: typeof hydrateRoot;
  act: typeof act;
  QueryClient: typeof QueryClient;
  QueryClientProvider: typeof QueryClientProvider;
  SecurityComplianceDashboard: React.ComponentType;
  MarketplaceSellPage: React.ComponentType;
};

// Each case loads React, both renderers and the pages in a fresh module
// registry, which is why these are dynamic imports: a second server render in
// one registry after a hydration trips React's dispatcher ("Invalid hook
// call"), which says nothing about the pages. The server render uses
// react-dom's Node build, as Next's server does (jest-environment-jsdom would
// otherwise pick the browser build, which needs MessageChannel); it also needs
// TextEncoder, which jsdom lacks, before it loads.
async function loadIsolated(): Promise<Isolated> {
  Object.assign(globalThis, { TextEncoder, TextDecoder });
  let loaded: Isolated | undefined;
  await jest.isolateModulesAsync(async () => {
    const rq = await import('@tanstack/react-query');
    loaded = {
      renderToString: (await import('react-dom/server.node')).renderToString,
      hydrateRoot: (await import('react-dom/client')).hydrateRoot,
      act: (await import('react')).act,
      QueryClient: rq.QueryClient,
      QueryClientProvider: rq.QueryClientProvider,
      SecurityComplianceDashboard: (await import('@/components/security/SecurityComplianceDashboard')).default,
      MarketplaceSellPage: (await import('@/app/marketplace/sell/page')).default,
    };
  });
  return loaded as Isolated;
}

async function serverThenHydrate(
  lib: Isolated,
  element: () => React.ReactElement,
  browserUser: { role: string; roles: string[] },
) {
  mockUser = null;
  const container = document.createElement('div');
  container.innerHTML = lib.renderToString(element());
  document.body.appendChild(container);

  mockUser = browserUser;
  const recoverable: unknown[] = [];
  const consoleError = jest.spyOn(console, 'error').mockImplementation(() => undefined);
  let root: Root | undefined;
  await lib.act(async () => {
    root = lib.hydrateRoot(container, element(), { onRecoverableError: (error) => recoverable.push(error) });
  });
  const hydrationLogs = consoleError.mock.calls.filter((args) => /hydrat|did not match/i.test(String(args[0])));
  consoleError.mockRestore();
  return {
    container,
    recoverable,
    hydrationLogs,
    unmount: () =>
      lib.act(() => {
        root?.unmount();
      }),
  };
}

function serveFetch(urls: string[]) {
  return jest.fn(async (input: RequestInfo | URL) => {
    urls.push(String(input));
    return { ok: false, status: 404, json: async () => ({}), text: async () => '{"error":"not found"}' } as Response;
  }) as unknown as typeof fetch;
}

describe('role-gated pages hydrate without a mismatch', () => {
  let urls: string[];

  beforeEach(() => {
    urls = [];
    global.fetch = serveFetch(urls);
  });

  it('security dashboard: admin in the browser', async () => {
    const lib = await loadIsolated();
    const view = await serverThenHydrate(lib, () => <lib.SecurityComplianceDashboard />, { role: 'admin', roles: [] });

    expect(view.recoverable).toEqual([]);
    expect(view.hydrationLogs).toEqual([]);
    expect(urls.some((u) => u.includes('/api/security/'))).toBe(true);
    await view.unmount();
  });

  it('security dashboard: viewer in the browser', async () => {
    const lib = await loadIsolated();
    const view = await serverThenHydrate(lib, () => <lib.SecurityComplianceDashboard />, { role: 'viewer', roles: [] });

    expect(view.recoverable).toEqual([]);
    expect(view.hydrationLogs).toEqual([]);
    expect(view.container.textContent).toContain('Administrators only');
    expect(urls).toEqual([]);
    await view.unmount();
  });

  it('sell page: operator in the browser', async () => {
    const lib = await loadIsolated();
    const client = new lib.QueryClient({ defaultOptions: { queries: { retry: false } } });
    const view = await serverThenHydrate(
      lib,
      () => (
        <lib.QueryClientProvider client={client}>
          <lib.MarketplaceSellPage />
        </lib.QueryClientProvider>
      ),
      { role: 'operator', roles: [] },
    );

    expect(view.recoverable).toEqual([]);
    expect(view.hydrationLogs).toEqual([]);
    expect(urls.some((u) => u.endsWith('/operators/me'))).toBe(true);
    await view.unmount();
  });
});
