/**
 * MarketplaceClient tests.
 *
 * Each test drives the client against a real HTTP server bound to
 * 127.0.0.1:0 and asserts the request it builds (method, path with query,
 * headers, JSON body), the value it parses back, and the error it raises on a
 * non-2xx response.
 */

import * as http from 'http';
import { AddressInfo } from 'net';

import { FabricAPIError } from '../src/fabric';
import {
  MarketplaceClient,
  MarketplaceEarnings,
  MarketplaceOffer,
  MarketplaceOrder,
} from '../src/marketplace';

interface RecordedRequest {
  method: string;
  path: string;
  headers: http.IncomingHttpHeaders;
  body: unknown;
}

interface MockReply {
  status?: number;
  body?: unknown;
}

interface MockServer {
  url: string;
  requests: RecordedRequest[];
}

const servers: http.Server[] = [];

afterEach(async () => {
  await Promise.all(
    servers.splice(0).map((server) => {
      const closed = Promise.withResolvers<void>();
      server.close(() => closed.resolve());
      return closed.promise;
    })
  );
});

async function startMockServer(
  reply: (req: RecordedRequest) => MockReply
): Promise<MockServer> {
  const requests: RecordedRequest[] = [];
  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', (chunk: Buffer) => chunks.push(chunk));
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8');
      const recorded: RecordedRequest = {
        method: req.method ?? '',
        path: req.url ?? '',
        headers: req.headers,
        body: raw === '' ? undefined : JSON.parse(raw),
      };
      requests.push(recorded);

      const { status = 200, body } = reply(recorded);
      res.writeHead(status, { 'Content-Type': 'application/json' });
      res.end(body === undefined ? '' : JSON.stringify(body));
    });
  });
  servers.push(server);

  const listening = Promise.withResolvers<void>();
  server.listen(0, '127.0.0.1', listening.resolve);
  await listening.promise;

  return {
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
    requests,
  };
}

function client(server: MockServer): MarketplaceClient {
  return new MarketplaceClient({ baseUrl: server.url, token: 'tok-1' });
}

const offer: MarketplaceOffer = {
  id: 'off-1',
  operator_organization_id: 'org-1',
  operator_name: 'Acme',
  node_id: 'node-a',
  title: 'Fast ARM',
  description: 'Spare arm64 capacity',
  tags: ['arm'],
  usd_per_vcpu_hour: 0.027,
  usd_per_gb_egress: 0.05,
  usd_per_migration: 0,
  max_vcpus: 4,
  max_memory_mb: 8192,
  max_disk_gb: 100,
  status: 'active',
  created_at: '2026-12-01T00:00:00Z',
  updated_at: '2026-12-01T00:00:00Z',
  node: {
    arch: 'arm64',
    cores: 14,
    mem_total_mb: 16384,
    mem_available_mb: 8192,
    storage_free_gb: 500,
    reachable: true,
  },
  link: null,
  rating_avg: 4.5,
  rating_count: 2,
};

const order: MarketplaceOrder = {
  id: 'ord-1',
  offer_id: 'off-1',
  offer_title: 'Fast ARM',
  node_id: 'node-a',
  buyer_organization_id: 'org-9',
  name: 'web',
  vcpus: 2,
  memory_mb: 2048,
  disk_gb: 10,
  image: 'cirros',
  vm_id: 'vm-7',
  usd_per_vcpu_hour: 0.027,
  usd_per_gb_egress: 0.05,
  usd_per_migration: 0,
  take_rate: 0.12,
  status: 'active',
  error: '',
  reviewed: false,
  created_at: '2026-12-04T10:00:00Z',
  started_at: '2026-12-04T10:00:05Z',
  ended_at: null,
  vm_state: 'running',
};

describe('MarketplaceClient offers', () => {
  it('lists offers with the bearer token and only the paging query when unfiltered', async () => {
    const server = await startMockServer(() => ({ body: { offers: [offer] } }));

    const offers = await client(server).listOffers();

    expect(offers).toEqual([offer]);
    expect(server.requests).toHaveLength(1);
    const [req] = server.requests;
    expect(req.method).toBe('GET');
    expect(req.path).toBe('/api/marketplace/offers?limit=500&offset=0');
    expect(req.headers.authorization).toBe('Bearer tok-1');
    expect(req.body).toBeUndefined();
  });

  it('reads every page of offers and orders', async () => {
    const second = { ...offer, id: 'off-2' };
    // One item per page, whatever the limit.
    const server = await startMockServer((req) => {
      const url = new URL(req.path, 'http://x');
      const offset = Number(url.searchParams.get('offset'));
      const key = url.pathname.endsWith('/offers') ? 'offers' : 'orders';
      const all = key === 'offers' ? [offer, second] : [order, { ...order, id: 'ord-2' }];
      return {
        body: { [key]: all.slice(offset, offset + 1), limit: 1, offset, has_more: offset + 1 < all.length },
      };
    });

    const offers = await client(server).listOffers({ arch: 'arm64' });
    const orders = await client(server).listOrders();

    expect(offers.map((o) => o.id)).toEqual(['off-1', 'off-2']);
    expect(orders.map((o) => o.id)).toEqual([order.id, 'ord-2']);
    expect(server.requests.map((r) => r.path)).toEqual([
      '/api/marketplace/offers?arch=arm64&limit=500&offset=0',
      '/api/marketplace/offers?arch=arm64&limit=500&offset=1',
      '/api/marketplace/orders?limit=500&offset=0',
      '/api/marketplace/orders?limit=500&offset=1',
    ]);
  });

  it('stops on an empty page even when has_more is set', async () => {
    const server = await startMockServer(() => ({ body: { offers: [], has_more: true } }));

    await expect(client(server).listOffers()).resolves.toEqual([]);
    expect(server.requests).toHaveLength(1);
  });

  it('sends the set filters as query parameters', async () => {
    const server = await startMockServer(() => ({ body: { offers: [] } }));

    const offers = await client(server).listOffers({
      q: 'fast arm',
      arch: 'arm64',
      min_vcpus: 2,
      sort: 'rating',
      tag: undefined,
      mine: true,
    });

    expect(offers).toEqual([]);
    expect(server.requests[0].path).toBe(
      '/api/marketplace/offers?q=fast+arm&arch=arm64&min_vcpus=2&sort=rating&mine=1&limit=500&offset=0'
    );
  });

  it('gets one offer with its reviews, escaping the id', async () => {
    const detail: MarketplaceOffer = {
      ...offer,
      reviews: [{ rating: 5, comment: 'quick', created_at: '2026-12-03T00:00:00Z' }],
    };
    const server = await startMockServer(() => ({ body: detail }));

    await expect(client(server).getOffer('off/1')).resolves.toEqual(detail);
    expect(server.requests[0].method).toBe('GET');
    expect(server.requests[0].path).toBe('/api/marketplace/offers/off%2F1');
  });
});

describe('MarketplaceClient orders', () => {
  it('creates an order with the JSON body', async () => {
    const server = await startMockServer(() => ({ status: 201, body: order }));

    const created = await client(server).createOrder({
      offer_id: 'off-1',
      name: 'web',
      vcpus: 2,
      memory_mb: 2048,
      disk_size_gb: 10,
      image: 'cirros',
    });

    expect(created).toEqual(order);
    const [req] = server.requests;
    expect(req.method).toBe('POST');
    expect(req.path).toBe('/api/marketplace/orders');
    expect(req.headers['content-type']).toBe('application/json');
    expect(req.body).toEqual({
      offer_id: 'off-1',
      name: 'web',
      vcpus: 2,
      memory_mb: 2048,
      disk_size_gb: 10,
      image: 'cirros',
    });
  });

  it('lists purchases by default and sales with the operator role', async () => {
    const server = await startMockServer(() => ({ body: { orders: [order] } }));
    const marketplace = client(server);

    await expect(marketplace.listOrders()).resolves.toEqual([order]);
    await expect(marketplace.listOrders('operator')).resolves.toEqual([order]);

    expect(server.requests.map((req) => `${req.method} ${req.path}`)).toEqual([
      'GET /api/marketplace/orders?limit=500&offset=0',
      'GET /api/marketplace/orders?role=operator&limit=500&offset=0',
    ]);
  });

  it('cancels an order without a body', async () => {
    const cancelled: MarketplaceOrder = {
      ...order,
      status: 'cancelled',
      ended_at: '2026-12-04T11:00:00Z',
    };
    const server = await startMockServer(() => ({ body: cancelled }));

    await expect(client(server).cancelOrder('ord-1')).resolves.toEqual(cancelled);
    const [req] = server.requests;
    expect(req.method).toBe('POST');
    expect(req.path).toBe('/api/marketplace/orders/ord-1/cancel');
    expect(req.body).toBeUndefined();
  });

  it('surfaces the server error message and status', async () => {
    const server = await startMockServer(() => ({
      status: 409,
      body: { error: 'offer node has no capacity' },
    }));

    const failure = client(server).createOrder({
      offer_id: 'off-1',
      name: 'web',
      vcpus: 1,
      memory_mb: 256,
      disk_size_gb: 1,
    });

    await expect(failure).rejects.toBeInstanceOf(FabricAPIError);
    await expect(failure).rejects.toMatchObject({
      status: 409,
      message:
        'POST /api/marketplace/orders failed (HTTP 409): offer node has no capacity',
    });
  });
});

describe('MarketplaceClient earnings', () => {
  it('reads the operator earnings', async () => {
    const earnings: MarketplaceEarnings = {
      pending_cents: 1234,
      accrued_cents: 880,
      paid_cents: 100000,
      by_offer: [
        { offer_id: 'off-1', title: 'Fast ARM', gross_cents: 1000, net_cents: 880, orders: 3 },
      ],
      monthly: [{ month: '2026-11', gross_cents: 1000, net_cents: 880 }],
    };
    const server = await startMockServer(() => ({ body: earnings }));

    await expect(client(server).earnings()).resolves.toEqual(earnings);
    expect(server.requests[0].method).toBe('GET');
    expect(server.requests[0].path).toBe('/api/marketplace/earnings');
  });

  it('logs in lazily with credentials before the first call', async () => {
    const server = await startMockServer((req) =>
      req.path === '/api/auth/login'
        ? { body: { token: 'jwt-9' } }
        : { body: { pending_cents: 0, accrued_cents: 0, paid_cents: 0, by_offer: [], monthly: [] } }
    );
    const marketplace = new MarketplaceClient({
      baseUrl: server.url,
      email: 'op@example.com',
      password: 'pw',
    });

    await marketplace.earnings();

    expect(server.requests.map((req) => `${req.method} ${req.path}`)).toEqual([
      'POST /api/auth/login',
      'GET /api/marketplace/earnings',
    ]);
    expect(server.requests[0].body).toEqual({ email: 'op@example.com', password: 'pw' });
    expect(server.requests[1].headers.authorization).toBe('Bearer jwt-9');
  });
});
