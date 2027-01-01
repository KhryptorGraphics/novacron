import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { axe, toHaveNoViolations } from 'jest-axe';

import { CreateVMDialog } from '@/components/vm/CreateVMDialog';

expect.extend(toHaveNoViolations);

jest.mock('@/components/ui/dialog', () => ({
  Dialog: ({ open, children }: { open?: boolean; children: React.ReactNode }) =>
    open ? <div role="dialog" aria-label="Dialog">{children}</div> : null,
  DialogContent: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DialogHeader: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DialogFooter: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DialogTitle: ({ children }: { children: React.ReactNode }) => <h2>{children}</h2>,
  DialogDescription: ({ children }: { children: React.ReactNode }) => <p>{children}</p>,
}));

jest.mock('@/components/ui/use-toast', () => {
  const toast = jest.fn();
  return { useToast: () => ({ toast }) };
});

// The image picker queries react-query and GET /api/images; the dialog test
// only needs to prove the chosen file name reaches the POST body.
jest.mock('@/components/vm/ImageSelect', () => ({
  ImageSelect: ({
    id,
    value,
    onChange,
  }: {
    id: string;
    value: string;
    onChange: (image: string) => void;
  }) => (
    <div>
      <label htmlFor={id}>Image</label>
      <input id={id} value={value} onChange={(event) => onChange(event.target.value)} />
    </div>
  ),
}));

type Call = { url: string; method: string; body?: string | undefined };

function respond(status: number, body: unknown) {
  return Promise.resolve({
    ok: status >= 200 && status < 300,
    status,
    text: () => Promise.resolve(JSON.stringify(body)),
    json: () => Promise.resolve(body),
  } as Response);
}

function mockFetch(handler: (call: Call) => Promise<Response>) {
  const calls: Call[] = [];
  global.fetch = jest.fn((input: RequestInfo | URL, init?: RequestInit) => {
    const call: Call = {
      url: new URL(String(input)).pathname,
      method: init?.method ?? 'GET',
      body: init?.body as string | undefined,
    };
    calls.push(call);
    return handler(call);
  }) as jest.Mock;
  return calls;
}

function renderDialog(onOpenChange = jest.fn()) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <CreateVMDialog open onOpenChange={onOpenChange} />
    </QueryClientProvider>,
  );
}

describe('CreateVMDialog', () => {
  afterEach(() => {
    jest.restoreAllMocks();
    window.localStorage.clear();
  });

  it('lets an admin pass PCI devices through', async () => {
    window.localStorage.setItem('authUser', JSON.stringify({ id: 'u1', email: 'a@test.local', role: 'admin' }));
    const calls = mockFetch((call) => {
      if (call.url === '/api/cluster/nodes') return respond(200, { nodes: [] });
      if (call.url === '/api/v1/networks') return respond(200, []);
      return respond(201, { id: 'vm-1', name: 'gpu-01', state: 'stopped' });
    });
    const onOpenChange = jest.fn();
    const { container } = renderDialog(onOpenChange);

    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'gpu-01' } });
    fireEvent.change(await screen.findByLabelText('PCI devices (passthrough)'), {
      target: { value: '0000:01:00.0, 0000:01:00.1' },
    });
    expect(await axe(container)).toHaveNoViolations();
    fireEvent.click(screen.getByRole('button', { name: 'Create' }));

    await waitFor(() => expect(onOpenChange).toHaveBeenCalledWith(false));
    const post = calls.find((call) => call.method === 'POST');
    expect(JSON.parse(post?.body ?? '{}').pci_devices).toEqual(['0000:01:00.0', '0000:01:00.1']);
  });

  it('hides PCI passthrough from operators', async () => {
    window.localStorage.setItem('authUser', JSON.stringify({ id: 'u2', email: 'o@test.local', role: 'operator' }));
    mockFetch((call) => {
      if (call.url === '/api/cluster/nodes') return respond(200, { nodes: [] });
      return respond(200, []);
    });
    renderDialog();

    await screen.findByRole('button', { name: 'Create' });
    expect(screen.queryByLabelText('PCI devices (passthrough)')).not.toBeInTheDocument();
  });

  it('posts the form and closes on success, without axe violations', async () => {
    const calls = mockFetch((call) => {
      if (call.url === '/api/cluster/nodes') {
        return respond(200, { nodes: [{ node_id: 'node-a', arch: 'x86_64', storage_free_gb: 100, reachable: true }] });
      }
      if (call.url === '/api/v1/networks') {
        return respond(200, []);
      }
      return respond(201, { id: 'vm-1', name: 'web-01', state: 'stopped', node_id: 'node-a', placed_on: 'node-a' });
    });
    const onOpenChange = jest.fn();
    const { container } = renderDialog(onOpenChange);

    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'web-01' } });
    fireEvent.change(screen.getByLabelText('Image'), { target: { value: 'cirros.qcow2' } });
    fireEvent.change(screen.getByLabelText('vCPUs'), { target: { value: '4' } });
    fireEvent.change(screen.getByLabelText('Memory (MB)'), { target: { value: '4096' } });
    fireEvent.change(screen.getByLabelText('Disk (GB)'), { target: { value: '40' } });
    fireEvent.click(screen.getByRole('button', { name: 'Create' }));

    await waitFor(() => expect(onOpenChange).toHaveBeenCalledWith(false));
    const post = calls.find((call) => call.method === 'POST');
    expect(post?.url).toBe('/api/v1/vms');
    expect(JSON.parse(post?.body ?? '{}')).toEqual({
      name: 'web-01',
      vcpus: 4,
      memory_mb: 4096,
      disk_size_gb: 40,
      image: 'cirros.qcow2',
    });

    expect(await axe(container)).toHaveNoViolations();
  });

  it('surfaces a server rejection in the dialog and stays open', async () => {
    const calls = mockFetch((call) => {
      if (call.url === '/api/cluster/nodes') return respond(200, { nodes: [] });
      if (call.url === '/api/v1/networks') return respond(200, []);
      return respond(400, { error: 'image must be the name of a file in the node\u2019s image directory' });
    });
    const onOpenChange = jest.fn();
    renderDialog(onOpenChange);

    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'web-01' } });
    fireEvent.click(screen.getByRole('button', { name: 'Create' }));

    expect(await screen.findByRole('alert')).toHaveTextContent('image must be the name of a file');
    expect(onOpenChange).not.toHaveBeenCalledWith(false);
    expect(calls.filter((call) => call.method === 'POST')).toHaveLength(1);
  });

  it('refuses to submit without a name', async () => {
    const calls = mockFetch((call) => {
      if (call.url === '/api/cluster/nodes') return respond(200, { nodes: [] });
      return respond(200, []);
    });
    renderDialog();

    fireEvent.click(screen.getByRole('button', { name: 'Create' }));

    expect(await screen.findByRole('alert')).toHaveTextContent('A name is required.');
    expect(calls.some((call) => call.method === 'POST')).toBe(false);
  });
});
