import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';

import { DeployDialog } from '@/components/marketplace/DeployDialog';
import type { Offer } from '@/lib/api/marketplace';

const push = jest.fn();
const toast = jest.fn();

jest.mock('next/navigation', () => ({
  useRouter: () => ({ push }),
}));

jest.mock('@/components/ui/use-toast', () => ({
  useToast: () => ({ toast }),
}));

const offer: Offer = {
  id: 'offer-1',
  operator_organization_id: 'org-1',
  operator_name: 'Acme Compute',
  node_id: 'fab-a',
  title: 'Small guests',
  description: '',
  tags: [],
  usd_per_vcpu_hour: 0.027,
  usd_per_gb_egress: 0.01,
  usd_per_migration: 0,
  max_vcpus: 4,
  max_memory_mb: 4096,
  max_disk_gb: 40,
  status: 'active',
  created_at: '2026-12-01T00:00:00Z',
  updated_at: '2026-12-01T00:00:00Z',
  node: null,
  link: null,
  rating_avg: 0,
  rating_count: 0,
};

type Call = { url: string; method: string; body: unknown };

function jsonResponse(status: number, payload: unknown) {
  return { ok: status >= 200 && status < 300, status, text: async () => JSON.stringify(payload), json: async () => payload };
}

function mockFetch(calls: Call[], images: { status: number; payload: unknown }, order: { status: number; payload: unknown }) {
  global.fetch = jest.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? 'GET';
    calls.push({ url, method, body: init?.body ? JSON.parse(String(init.body)) : undefined });
    if (url.includes('/api/images')) {
      return jsonResponse(images.status, images.payload);
    }
    if (url.endsWith('/api/marketplace/orders') && method === 'POST') {
      return jsonResponse(order.status, order.payload);
    }
    return jsonResponse(404, { error: 'not found' });
  }) as unknown as typeof fetch;
}

function renderDialog() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
    logger: { log: () => undefined, warn: () => undefined, error: () => undefined },
  });
  return render(
    <QueryClientProvider client={client}>
      <DeployDialog offer={offer} open onOpenChange={() => undefined} />
    </QueryClientProvider>,
  );
}

describe('DeployDialog image selection', () => {
  beforeAll(() => {
    // Radix Select uses pointer capture and scrollIntoView, which jsdom lacks.
    Element.prototype.hasPointerCapture = () => false;
    Element.prototype.releasePointerCapture = () => undefined;
    Element.prototype.scrollIntoView = () => undefined;
  });

  beforeEach(() => {
    push.mockReset();
    toast.mockReset();
  });

  it('lists the offer node images and orders the chosen one by bare name', async () => {
    const calls: Call[] = [];
    mockFetch(
      calls,
      { status: 200, payload: { images: [{ name: 'cirros.qcow2', size_bytes: 21233664, format: 'qcow2' }] } },
      { status: 201, payload: { id: 'order-1', name: 'guest', status: 'active', node_id: 'fab-a' } },
    );
    const user = userEvent.setup();
    renderDialog();

    expect(await screen.findByText('1 image on fab-a.')).toBeInTheDocument();
    expect(calls[0].url).toBe('http://localhost:8090/api/images?node_id=fab-a');

    await user.type(screen.getByLabelText('Name'), 'guest');
    await user.click(screen.getByRole('combobox', { name: 'Image' }));
    await user.click(await screen.findByRole('option', { name: /cirros\.qcow2 \(qcow2, 20 MB\)/ }));
    await user.click(screen.getByRole('button', { name: 'Place order' }));

    await waitFor(() => expect(push).toHaveBeenCalledWith('/marketplace/orders'));
    const order = calls.find((call) => call.method === 'POST');
    expect(order?.body).toMatchObject({ offer_id: 'offer-1', name: 'guest', image: 'cirros.qcow2' });
  });

  it('defaults to a blank disk and says so when the node has no images', async () => {
    const calls: Call[] = [];
    mockFetch(calls, { status: 200, payload: { images: [] } }, { status: 201, payload: { id: 'o', name: 'g', status: 'active', node_id: 'fab-a' } });
    const user = userEvent.setup();
    renderDialog();

    expect(await screen.findByText('No disk images on fab-a; the guest gets a blank disk.')).toBeInTheDocument();
    await user.type(screen.getByLabelText('Name'), 'g');
    await user.click(screen.getByRole('button', { name: 'Place order' }));
    await waitFor(() => expect(calls.some((call) => call.method === 'POST')).toBe(true));
    expect(calls.find((call) => call.method === 'POST')?.body).toMatchObject({ image: '' });
  });

  it('reports a failed image listing', async () => {
    mockFetch([], { status: 403, payload: { error: 'forbidden' } }, { status: 201, payload: {} });
    renderDialog();

    expect(await screen.findByText('Images on fab-a could not be listed: forbidden')).toBeInTheDocument();
  });

  it('shows the server 400 message when the image is refused', async () => {
    mockFetch(
      [],
      { status: 200, payload: { images: [] } },
      { status: 400, payload: { error: 'image must be the name of a file in the node image directory' } },
    );
    const user = userEvent.setup();
    renderDialog();

    await screen.findByText('No disk images on fab-a; the guest gets a blank disk.');
    await user.type(screen.getByLabelText('Name'), 'g');
    await user.click(screen.getByRole('button', { name: 'Place order' }));

    expect(await screen.findByText('image must be the name of a file in the node image directory')).toBeInTheDocument();
    expect(push).not.toHaveBeenCalled();
  });
});
