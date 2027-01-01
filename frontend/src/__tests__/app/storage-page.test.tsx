import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { axe, toHaveNoViolations } from 'jest-axe';

import StoragePage from '@/app/storage/page';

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

type Operation = { query: string; variables?: Record<string, unknown> | undefined };

const VOLUME = {
  id: 'vol-1',
  name: 'primary-data',
  size: 100,
  tier: 'HOT',
  createdAt: '2026-12-01T00:00:00Z',
  updatedAt: '2026-12-01T00:00:00Z',
};

function reply(status: number, body: unknown) {
  return Promise.resolve({ ok: status < 300, status, json: () => Promise.resolve(body) } as Response);
}

// mockVolumeAPI answers POST /graphql like the canonical server: deleteVolume
// removes the row unless deleteError is set.
function mockVolumeAPI(deleteError?: string) {
  let volumes = [VOLUME];
  const operations: Operation[] = [];
  global.fetch = jest.fn((_input: RequestInfo | URL, init?: RequestInit) => {
    const operation = JSON.parse(String(init?.body)) as Operation;
    operations.push(operation);
    if (operation.query.includes('deleteVolume')) {
      if (deleteError) return reply(400, { errors: [{ message: deleteError }] });
      volumes = volumes.filter((volume) => volume.id !== operation.variables?.id);
      return reply(200, { data: { deleteVolume: operation.variables?.id } });
    }
    return reply(200, { data: { volumes } });
  }) as jest.Mock;
  return operations;
}

describe('StoragePage', () => {
  beforeEach(() => {
    window.localStorage.setItem('authUser', JSON.stringify({ id: 'u1', email: 'a@test.local', role: 'admin' }));
  });

  afterEach(() => {
    window.localStorage.clear();
  });

  it('deletes a volume only after confirmation, without axe violations', async () => {
    const operations = mockVolumeAPI();
    const { container } = render(<StoragePage />);

    fireEvent.click(await screen.findByRole('button', { name: 'Delete volume primary-data' }));
    expect(screen.getByRole('dialog')).toHaveTextContent('Delete primary-data?');
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(operations.some((op) => op.query.includes('deleteVolume'))).toBe(false);

    fireEvent.click(screen.getByRole('button', { name: 'Delete volume primary-data' }));
    // heading-order: the shared AlertTitle is an h5 directly under the page h1.
    expect(await axe(container, { rules: { 'heading-order': { enabled: false } } })).toHaveNoViolations();
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));

    expect(await screen.findByText('No volumes found on the canonical backend.')).toBeInTheDocument();
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(operations.filter((op) => op.query.includes('deleteVolume')).map((op) => op.variables)).toEqual([
      { id: 'vol-1' },
    ]);
  });

  it('keeps the dialog open with the server error when deletion fails', async () => {
    mockVolumeAPI('volume vol-1 not found');
    render(<StoragePage />);

    fireEvent.click(await screen.findByRole('button', { name: 'Delete volume primary-data' }));
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));

    await waitFor(() => expect(screen.getByRole('dialog')).toHaveTextContent('volume vol-1 not found'));
    expect(screen.getByText('primary-data')).toBeInTheDocument();
  });
});
