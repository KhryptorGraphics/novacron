import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { axe, toHaveNoViolations } from 'jest-axe';

import { DeleteVMDialog } from '@/components/vm/DeleteVMDialog';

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

const VM_ID = '11111111-1111-1111-1111-111111111111';

type Call = { url: string; method: string };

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
    const call: Call = { url: new URL(String(input)).pathname, method: init?.method ?? 'GET' };
    calls.push(call);
    return handler(call);
  }) as jest.Mock;
  return calls;
}

function renderDialog(props: { onOpenChange?: jest.Mock; onDeleted?: jest.Mock } = {}) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <DeleteVMDialog
        vmId={VM_ID}
        vmName="web-01"
        open
        onOpenChange={props.onOpenChange ?? jest.fn()}
        {...(props.onDeleted ? { onDeleted: props.onDeleted } : {})}
      />
    </QueryClientProvider>,
  );
}

describe('DeleteVMDialog', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('deletes the VM and closes, without axe violations', async () => {
    const calls = mockFetch(() => respond(200, { id: VM_ID, status: 'deleted' }));
    const onOpenChange = jest.fn();
    const onDeleted = jest.fn();
    const { container } = renderDialog({ onOpenChange, onDeleted });

    expect(await axe(container)).toHaveNoViolations();
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));

    await waitFor(() => expect(onOpenChange).toHaveBeenCalledWith(false));
    expect(calls).toEqual([{ url: `/api/v1/vms/${VM_ID}`, method: 'DELETE' }]);
    expect(onDeleted).toHaveBeenCalledWith(VM_ID);
  });

  it('keeps the dialog open and shows the server message when the driver fails', async () => {
    mockFetch(() => respond(500, { error: 'failed to delete VM; its record was kept' }));
    const onOpenChange = jest.fn();
    renderDialog({ onOpenChange });

    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));

    expect(await screen.findByRole('alert')).toHaveTextContent('its record was kept');
    expect(onOpenChange).not.toHaveBeenCalledWith(false);
  });
});
