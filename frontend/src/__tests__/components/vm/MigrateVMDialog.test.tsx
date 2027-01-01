import { fireEvent, render, screen } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';

import { MigrateVMDialog } from '@/components/vm/MigrateVMDialog';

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

// Radix Select needs pointer-event plumbing jsdom does not have; a native
// select keeps the dialog's choice handling under test.
jest.mock('@/components/ui/select', () => ({
  Select: ({
    value,
    onValueChange,
    disabled,
    children,
  }: {
    value?: string;
    onValueChange?: (value: string) => void;
    disabled?: boolean;
    children: React.ReactNode;
  }) => (
    <select value={value} disabled={disabled} onChange={(event) => onValueChange?.(event.target.value)}>
      {children}
    </select>
  ),
  SelectTrigger: () => null,
  SelectValue: () => null,
  SelectContent: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  SelectItem: ({ value, children }: { value: string; children: React.ReactNode }) => (
    <option value={value}>{children}</option>
  ),
}));

const VM_ID = '11111111-1111-1111-1111-111111111111';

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

function nodes() {
  return {
    nodes: [
      { node_id: 'node-a', arch: 'x86_64', mem_total_mb: 4096, mem_allocated_mb: 0, reachable: true },
      { node_id: 'node-b', arch: 'x86_64', mem_total_mb: 8192, mem_allocated_mb: 1024, reachable: true },
      { node_id: 'node-c', arch: 'x86_64', mem_total_mb: 4096, mem_allocated_mb: 0, reachable: false },
    ],
  };
}

function renderDialog(onOpenChange = jest.fn()) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MigrateVMDialog
        vmId={VM_ID}
        vmName="web-01"
        sourceNodeId="node-a"
        open
        onOpenChange={onOpenChange}
        pollMs={10}
      />
    </QueryClientProvider>,
  );
}

describe('MigrateVMDialog', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('offers only reachable peers other than the source and tracks the admitted transfer', async () => {
    const calls = mockFetch((call) => {
      if (call.url === '/api/cluster/nodes') return respond(200, nodes());
      if (call.method === 'POST') {
        return respond(202, { transfer_id: 'transfer-1', status: 'queued', compression: 'none' });
      }
      return respond(200, {
        transfer_id: 'transfer-1',
        status: 'completed',
        target_node: 'node-b',
        compression: 'none',
      });
    });
    const onOpenChange = jest.fn();
    renderDialog(onOpenChange);

    expect(await screen.findByRole('option', { name: /node-b/ })).toBeInTheDocument();
    expect(screen.queryByRole('option', { name: /node-a/ })).not.toBeInTheDocument();
    expect(screen.queryByRole('option', { name: /node-c/ })).not.toBeInTheDocument();

    fireEvent.change(screen.getAllByRole('combobox')[0], { target: { value: 'node-b' } });
    fireEvent.click(screen.getByRole('button', { name: 'Migrate' }));

    expect(await screen.findByText(/completed/)).toBeInTheDocument();
    const post = calls.find((call) => call.method === 'POST');
    expect(post?.url).toBe('/api/transfers');
    expect(JSON.parse(post?.body ?? '{}')).toEqual({ kind: 'migration', vm_id: VM_ID, target_node: 'node-b' });
    expect(onOpenChange).not.toHaveBeenCalledWith(false);
  });

  it('offers no cold migration and sends the block type when chosen', async () => {
    const calls = mockFetch((call) => {
      if (call.url === '/api/cluster/nodes') return respond(200, nodes());
      if (call.method === 'POST') return respond(202, { transfer_id: 'transfer-2', status: 'queued' });
      return respond(200, { transfer_id: 'transfer-2', status: 'completed', target_node: 'node-b' });
    });
    renderDialog();

    await screen.findByRole('option', { name: /node-b/ });
    const type = screen.getAllByRole('combobox')[1];
    expect(Array.from(type.querySelectorAll('option')).map((option) => option.value)).toEqual(['default', 'block']);
    fireEvent.change(screen.getAllByRole('combobox')[0], { target: { value: 'node-b' } });
    fireEvent.change(type, { target: { value: 'block' } });
    fireEvent.click(screen.getByRole('button', { name: 'Migrate' }));

    expect(await screen.findByText(/completed/)).toBeInTheDocument();
    const post = calls.find((call) => call.method === 'POST');
    expect(JSON.parse(post?.body ?? '{}')).toMatchObject({ migration_type: 'block' });
  });

  it('surfaces the same-architecture gate message', async () => {
    mockFetch((call) => {
      if (call.url === '/api/cluster/nodes') return respond(200, nodes());
      return respond(422, { error: 'migration_arch_mismatch: source is amd64, target is arm64' });
    });
    renderDialog();

    await screen.findByRole('option', { name: /node-b/ });
    fireEvent.change(screen.getAllByRole('combobox')[0], { target: { value: 'node-b' } });
    fireEvent.click(screen.getByRole('button', { name: 'Migrate' }));

    expect(await screen.findByRole('alert')).toHaveTextContent('migration_arch_mismatch');
  });

  it('reports when the fabric has no other reachable node', async () => {
    mockFetch(() => respond(200, { nodes: [nodes().nodes[0]] }));
    renderDialog();

    expect(await screen.findByText(/No other reachable node/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Migrate' })).toBeDisabled();
  });
});
