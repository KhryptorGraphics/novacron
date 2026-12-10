import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';

import WorkUnitsPanel from '@/components/admin/WorkUnitsPanel';

jest.mock('@/components/ui/dialog', () => ({
  Dialog: ({ open, children }: { open?: boolean; children: React.ReactNode }) =>
    open ? <>{children}</> : null,
  DialogContent: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DialogHeader: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DialogTitle: ({ children }: { children: React.ReactNode }) => <h2>{children}</h2>,
  DialogDescription: ({ children }: { children: React.ReactNode }) => <p>{children}</p>,
}));

jest.mock('@/components/ui/use-toast', () => {
  const toast = jest.fn();
  return { useToast: () => ({ toast }) };
});

jest.mock('@/lib/auth', () => ({
  authService: {
    getToken: jest.fn(() => 'test-token'),
  },
}));

function jsonResponse(payload: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => payload,
    text: async () => JSON.stringify(payload),
  } as Response;
}

const submittedUnit = {
  work_unit_id: 'wu-1',
  job_id: 'wu-1',
  vm_id: 'vm-1',
  node_id: 'node-a',
  status: 'queued',
  attempts: 0,
  attempt_limit: 3,
  artifact_hashes: ['abc123'],
  input_bytes: 1024,
};

const unitDetail = {
  ...submittedUnit,
  name: 'nightly',
  command: '/usr/bin/echo',
  status: 'failed',
  error: '',
  attempts: 1,
  checkpoint: { available: true, size_bytes: 2048 },
  checkpoint_state: 'saved',
  created_at: '2026-12-10T10:00:00Z',
  logs: { stdout: 'finished\n', stderr: 'boom\n' },
};

function renderPanel() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <WorkUnitsPanel />
    </QueryClientProvider>,
  );
}

describe('WorkUnitsPanel', () => {
  it('submits a work unit with the trusted-operator marker and lists it', async () => {
    const fetchMock = jest.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method || 'GET').toUpperCase();
      if (url.endsWith('/api/compute/work-units') && method === 'POST') {
        return jsonResponse(submittedUnit, 201);
      }
      if (url.endsWith('/retry') && method === 'POST') {
        return jsonResponse({ ...submittedUnit, status: 'running', attempts: 2 });
      }
      if (url.includes('/api/compute/work-units/') && method === 'GET') {
        return jsonResponse(unitDetail);
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    });
    global.fetch = fetchMock as unknown as typeof fetch;

    renderPanel();

    await userEvent.type(screen.getByLabelText('Command'), '/usr/bin/echo');
    await userEvent.type(screen.getByLabelText(/Artifact SHA-256 hashes/), 'abc123');
    await userEvent.click(screen.getByRole('button', { name: /Submit work unit/ }));

    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    const submitCall = fetchMock.mock.calls.find(
      ([input, init]) =>
        String(input).endsWith('/api/compute/work-units') && init?.method === 'POST',
    );
    expect(submitCall).toBeDefined();
    if (!submitCall) {
      throw new Error('the submit request was not issued');
    }
    const [, init] = submitCall;
    expect(init).toBeDefined();
    if (!init) {
      throw new Error('the submit request carried no init');
    }
    expect(new Headers(init.headers).get('X-NovaCron-Trusted-Operator')).toBe('1');
    // The request body is JSON this test constructed; name the shape it reads.
    const body = JSON.parse(String(init.body)) as { command: string; artifact_hashes: string[] };
    expect(body.command).toBe('/usr/bin/echo');
    expect(body.artifact_hashes).toEqual(['abc123']);

    expect(await screen.findByText('wu-1')).toBeInTheDocument();
    expect(await screen.findByText('failed')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: /Retry/ }));
    await waitFor(() =>
      expect(
        fetchMock.mock.calls.some(([input]) => String(input).endsWith('/retry')),
      ).toBe(true),
    );

    await userEvent.type(screen.getByLabelText('Track work unit id'), 'wu-2');
    await userEvent.click(screen.getByRole('button', { name: 'Track' }));
    expect(await screen.findByText('wu-2')).toBeInTheDocument();
  });

  it('surfaces the server message when the route refuses the submission', async () => {
    global.fetch = jest.fn(async () =>
      jsonResponse({ error: 'work-unit execution is restricted to admins' }, 403),
    ) as unknown as typeof fetch;

    renderPanel();

    await userEvent.type(screen.getByLabelText('Command'), '/usr/bin/echo');
    await userEvent.type(screen.getByLabelText(/Artifact SHA-256 hashes/), 'abc123');
    await userEvent.click(screen.getByRole('button', { name: /Submit work unit/ }));

    expect(await screen.findByText('work-unit execution is restricted to admins')).toBeInTheDocument();
  });
});
