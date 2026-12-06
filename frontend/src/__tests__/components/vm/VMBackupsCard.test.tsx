import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { axe, toHaveNoViolations } from 'jest-axe';

import { VMBackupsCard } from '@/components/vm/VMBackupsCard';

expect.extend(toHaveNoViolations);

// Radix Dialog renders through a portal and only mounts its content while
// open; inline it (honoring `open`) so assertions and axe see the dialog.
jest.mock('@/components/ui/dialog', () => ({
  Dialog: ({ open, children }: { open?: boolean; children: React.ReactNode }) =>
    // Radix labels the real dialog by its title; the inline stand-in carries a name.
    open ? <div role="dialog" aria-label="Dialog">{children}</div> : null,
  DialogContent: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DialogHeader: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DialogFooter: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DialogTitle: ({ children }: { children: React.ReactNode }) => <h2>{children}</h2>,
  DialogDescription: ({ children }: { children: React.ReactNode }) => <p>{children}</p>,
}));

const VM_ID = '11111111-1111-1111-1111-111111111111';

const completed = {
  id: 'aaaaaaaa-0000-0000-0000-000000000001',
  vm_id: VM_ID,
  vm_name: 'web-01',
  organization_id: null,
  node_id: 'node-a',
  size_bytes: 3 * 1024 * 1024,
  sha256: 'ab12',
  status: 'completed',
  error: '',
  created_at: '2026-12-01T10:00:00Z',
  completed_at: '2026-12-01T10:01:00Z',
};

const failed = {
  ...completed,
  id: 'aaaaaaaa-0000-0000-0000-000000000002',
  status: 'failed',
  size_bytes: 0,
  error: 'qemu-img convert: exit status 1',
  created_at: '2026-11-30T10:00:00Z',
  completed_at: null,
};

type Call = { url: string; method: string; body?: string | undefined };

function respond(status: number, body: unknown) {
  return Promise.resolve({
    ok: status >= 200 && status < 300,
    status,
    text: () => Promise.resolve(JSON.stringify(body)),
  } as Response);
}

function mockFetch(handler: (call: Call) => Promise<Response>) {
  const calls: Call[] = [];
  global.fetch = jest.fn((input: RequestInfo | URL, init?: RequestInit) => {
    const call: Call = { url: new URL(String(input)).pathname, method: init?.method ?? 'GET', body: init?.body as string | undefined };
    calls.push(call);
    return handler(call);
  }) as jest.Mock;
  return calls;
}

describe('VMBackupsCard', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('lists backups with status, size and failure reason, and has no axe violations', async () => {
    mockFetch(() => respond(200, { backups: [completed, failed] }));
    const { container } = render(<VMBackupsCard vmId={VM_ID} canOperate />);

    expect(await screen.findByText('completed')).toBeInTheDocument();
    expect(screen.getByText('failed')).toBeInTheDocument();
    expect(screen.getByText('3.0 MB')).toBeInTheDocument();
    expect(screen.getByText('qemu-img convert: exit status 1')).toBeInTheDocument();
    expect((global.fetch as jest.Mock).mock.calls[0][0]).toMatch(new RegExp(`/api/v1/vms/${VM_ID}/backups$`));

    expect(await axe(container)).toHaveNoViolations();
  });

  it('shows an empty state and a load error', async () => {
    mockFetch(() => respond(200, { backups: [] }));
    const { unmount } = render(<VMBackupsCard vmId={VM_ID} canOperate />);
    expect(await screen.findByText('No backups yet.')).toBeInTheDocument();
    unmount();

    mockFetch(() => respond(500, { error: 'failed to query backups' }));
    render(<VMBackupsCard vmId={VM_ID} canOperate />);
    expect(await screen.findByRole('alert')).toHaveTextContent('failed to query backups');
  });

  it('starts a backup and refreshes the list', async () => {
    let listed = 0;
    const calls = mockFetch((call) => {
      if (call.method === 'POST') return respond(202, { backup_id: completed.id, status: 'running' });
      listed += 1;
      return respond(200, { backups: listed > 1 ? [completed] : [] });
    });
    render(<VMBackupsCard vmId={VM_ID} canOperate />);
    await screen.findByText('No backups yet.');

    fireEvent.click(screen.getByRole('button', { name: 'Back up now' }));

    expect(await screen.findByText('completed')).toBeInTheDocument();
    expect(calls.find((c) => c.method === 'POST')?.url).toBe(`/api/v1/vms/${VM_ID}/backups`);
  });

  it('restores a completed backup under the entered name', async () => {
    const calls = mockFetch((call) => {
      if (call.url.endsWith('/restore')) {
        return respond(201, { id: 'new-vm', name: 'web-01-copy', state: 'stopped', node_id: 'node-a', restored_from: completed.id });
      }
      return respond(200, { backups: [completed] });
    });
    render(<VMBackupsCard vmId={VM_ID} canOperate />);
    fireEvent.click(await screen.findByRole('button', { name: /^Restore backup from/ }));

    const dialog = screen.getByRole('dialog');
    const input = within(dialog).getByLabelText('New VM name');
    expect(input).toHaveValue('web-01-restore');
    fireEvent.change(input, { target: { value: 'web-01-copy' } });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Restore' }));

    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    const restore = calls.find((c) => c.url.endsWith('/restore'));
    expect(restore?.url).toBe(`/api/v1/backups/${completed.id}/restore`);
    expect(JSON.parse(restore?.body ?? '{}')).toEqual({ name: 'web-01-copy' });
  });

  it('shows the server message when a restore is refused', async () => {
    mockFetch((call) =>
      call.url.endsWith('/restore')
        ? respond(409, { error: 'backup lives on node node-b' })
        : respond(200, { backups: [completed] }),
    );
    const { container } = render(<VMBackupsCard vmId={VM_ID} canOperate />);
    fireEvent.click(await screen.findByRole('button', { name: /^Restore backup from/ }));
    fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Restore' }));

    expect(await within(screen.getByRole('dialog')).findByRole('alert')).toHaveTextContent('backup lives on node node-b');
    expect(await axe(container)).toHaveNoViolations();
  });

  it('offers the cluster nodes, defaults to the holder and restores on the chosen peer', async () => {
    const calls = mockFetch((call) => {
      if (call.url === '/api/cluster/nodes') {
        return respond(200, {
          nodes: [
            { node_id: 'node-a', reachable: true, arch: 'x86_64' },
            { node_id: 'node-b', reachable: true, arch: 'x86_64' },
            { node_id: 'node-c', reachable: false, arch: 'x86_64' },
          ],
        });
      }
      if (call.url.endsWith('/restore')) {
        return respond(201, { id: 'new-vm', name: 'web-01-restore', state: 'running', node_id: 'node-b', restored_from: completed.id });
      }
      return respond(200, { backups: [completed] });
    });
    const { container } = render(<VMBackupsCard vmId={VM_ID} canOperate />);
    fireEvent.click(await screen.findByRole('button', { name: /^Restore backup from/ }));

    const dialog = screen.getByRole('dialog');
    const select = within(dialog).getByLabelText('Restore on node');
    expect(select).toHaveValue('node-a');
    expect(await within(dialog).findByRole('option', { name: 'node-b' })).toBeEnabled();
    expect(within(dialog).getByRole('option', { name: 'node-a (holds the backup)' })).toBeEnabled();
    expect(within(dialog).getByRole('option', { name: 'node-c (unreachable)' })).toBeDisabled();
    expect(within(dialog).getByText(/created on node-a, which holds the backup file/)).toBeInTheDocument();
    expect(await axe(container)).toHaveNoViolations();

    fireEvent.change(select, { target: { value: 'node-b' } });
    expect(within(dialog).getByText(/copied from node-a to node-b, checked against its SHA-256/)).toBeInTheDocument();
    fireEvent.click(within(dialog).getByRole('button', { name: 'Restore' }));

    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    const restore = calls.find((c) => c.url.endsWith('/restore'));
    expect(JSON.parse(restore?.body ?? '{}')).toEqual({ name: 'web-01-restore', node_id: 'node-b' });
  });

  it('keeps the dialog open with the transfer error when the peer restore fails', async () => {
    const transferError =
      'restore on node node-b failed (502 Bad Gateway): backup transfer failed verification: sha256 0f00, expected ab12';
    mockFetch((call) => {
      if (call.url === '/api/cluster/nodes') {
        return respond(200, { nodes: [{ node_id: 'node-a', reachable: true }, { node_id: 'node-b', reachable: true }] });
      }
      if (call.url.endsWith('/restore')) return respond(502, { error: transferError });
      return respond(200, { backups: [completed] });
    });
    const { container } = render(<VMBackupsCard vmId={VM_ID} canOperate />);
    fireEvent.click(await screen.findByRole('button', { name: /^Restore backup from/ }));
    const dialog = screen.getByRole('dialog');
    await within(dialog).findByRole('option', { name: 'node-b' });
    fireEvent.change(within(dialog).getByLabelText('Restore on node'), { target: { value: 'node-b' } });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Restore' }));

    expect(await within(dialog).findByRole('alert')).toHaveTextContent(transferError);
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    expect(within(dialog).getByRole('button', { name: 'Restore' })).toBeEnabled();
    expect(await axe(container)).toHaveNoViolations();
  });

  it('still restores on the holder when the node list cannot be loaded', async () => {
    const calls = mockFetch((call) => {
      if (call.url === '/api/cluster/nodes') return respond(503, { error: 'cluster inventory unavailable' });
      if (call.url.endsWith('/restore')) {
        return respond(201, { id: 'new-vm', name: 'web-01-restore', state: 'running', node_id: 'node-a', restored_from: completed.id });
      }
      return respond(200, { backups: [completed] });
    });
    render(<VMBackupsCard vmId={VM_ID} canOperate />);
    fireEvent.click(await screen.findByRole('button', { name: /^Restore backup from/ }));
    const dialog = screen.getByRole('dialog');
    expect(await within(dialog).findByText(/Other nodes could not be listed: cluster inventory unavailable/)).toBeInTheDocument();
    expect(within(dialog).getAllByRole('option')).toHaveLength(1);
    fireEvent.click(within(dialog).getByRole('button', { name: 'Restore' }));
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    expect(JSON.parse(calls.find((c) => c.url.endsWith('/restore'))?.body ?? '{}')).toEqual({ name: 'web-01-restore' });
  });

  it('deletes a backup after confirmation', async () => {
    let deleted = false;
    const calls = mockFetch((call) => {
      if (call.method === 'DELETE') {
        deleted = true;
        return respond(200, { id: completed.id, status: 'deleted' });
      }
      return respond(200, { backups: deleted ? [] : [completed] });
    });
    render(<VMBackupsCard vmId={VM_ID} canOperate />);
    fireEvent.click(await screen.findByRole('button', { name: /^Delete backup from/ }));
    fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Delete backup' }));

    expect(await screen.findByText('No backups yet.')).toBeInTheDocument();
    expect(calls.find((c) => c.method === 'DELETE')?.url).toBe(`/api/v1/backups/${completed.id}`);
  });

  it('disables every action for viewers and while a backup runs', async () => {
    mockFetch(() => respond(200, { backups: [{ ...completed, status: 'running', id: 'r1' }, completed] }));
    const { unmount } = render(<VMBackupsCard vmId={VM_ID} canOperate={false} />);
    await screen.findByText('running');
    expect(screen.getByRole('button', { name: 'Back up now' })).toBeDisabled();
    for (const button of screen.getAllByRole('button', { name: /^(Restore|Delete) backup from/ })) {
      expect(button).toBeDisabled();
    }
    unmount();

    render(<VMBackupsCard vmId={VM_ID} canOperate />);
    await screen.findByText('running');
    expect(screen.getByRole('button', { name: 'Back up now' })).toBeDisabled();
    const [runningRestore] = screen.getAllByRole('button', { name: /^Restore backup from/ });
    expect(runningRestore).toBeDisabled();
  });
});
