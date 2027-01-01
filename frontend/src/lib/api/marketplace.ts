import { buildApiUrl } from '@/lib/api/origin';
import { authService } from '@/lib/auth';

// Types mirror the marketplace JSON served by backend/cmd/api-server
// (marketplace.go, marketplace_orders.go, marketplace_payouts.go). Money in
// *_cents fields is integer US cents; usd_* prices are plain numbers.

const BASE = '/api/marketplace';

export type OperatorStatus = 'active' | 'suspended';

export type MarketplaceOperator = {
  organization_id: string;
  display_name: string;
  description: string;
  contact_email: string;
  stripe_account_id: string;
  status: OperatorStatus;
  created_at: string;
  updated_at: string;
};

export type OfferStatus = 'draft' | 'active' | 'paused' | 'retired';

export type OfferNode = {
  arch: string;
  cores: number;
  mem_total_mb: number;
  mem_available_mb: number;
  storage_free_gb: number;
  reachable: boolean;
  // 'draining' or 'drained' while the node is in maintenance: no orders.
  drain_state?: string;
};

// Only measured figures are sent; an unmeasured one is absent.
export type OfferLink = {
  rtt_ms?: number;
  throughput_bps?: number;
};

export type OfferReview = {
  rating: number;
  comment: string;
  created_at: string;
};

export type Offer = {
  id: string;
  operator_organization_id: string;
  operator_name: string;
  node_id: string;
  title: string;
  description: string;
  tags: string[];
  usd_per_vcpu_hour: number;
  usd_per_gb_egress: number;
  usd_per_migration: number;
  max_vcpus: number;
  max_memory_mb: number;
  max_disk_gb: number;
  status: OfferStatus;
  created_at: string;
  updated_at: string;
  node: OfferNode | null;
  link: OfferLink | null;
  rating_avg: number;
  rating_count: number;
  reviews?: OfferReview[];
};

export type OrderStatus = 'provisioning' | 'active' | 'completed' | 'cancelled' | 'failed';

export type Order = {
  id: string;
  offer_id: string;
  offer_title: string;
  node_id: string;
  buyer_organization_id: string;
  name: string;
  vcpus: number;
  memory_mb: number;
  disk_gb: number;
  image: string;
  vm_id: string;
  usd_per_vcpu_hour: number;
  usd_per_gb_egress: number;
  usd_per_migration: number;
  take_rate: number;
  status: OrderStatus;
  error: string;
  reviewed: boolean;
  created_at: string;
  started_at: string | null;
  ended_at: string | null;
  vm_state?: string;
  // Set when the guest's node was not asked (known down, or the refresh budget
  // ran out): vm_state and status are the stored ones.
  vm_state_stale?: boolean;
};

export type MarketplaceNode = {
  node_id: string;
  arch: string;
  cores: number;
  mem_total_mb: number;
  mem_available_mb: number;
  storage_free_gb: number;
  reachable: boolean;
  operator_organization_id: string | null;
  operator_name: string | null;
};

// 'paying': the Stripe transfer was started and not yet recorded; paying it
// again resumes the same transfer.
export type PayoutStatus = 'accrued' | 'paying' | 'paid';

export type Payout = {
  id: string;
  operator_organization_id: string;
  operator_name: string;
  gross_cents: number;
  fee_cents: number;
  net_cents: number;
  status: PayoutStatus;
  payment_provider: string;
  payment_reference: string;
  created_at: string;
  paid_at: string | null;
};

export type Earnings = {
  pending_cents: number;
  accrued_cents: number;
  paid_cents: number;
  by_offer: { offer_id: string; title: string; gross_cents: number; net_cents: number; orders: number }[];
  monthly: { month: string; gross_cents: number; net_cents: number }[];
};

export type AdminStats = {
  gmv_cents: number;
  fee_cents: number;
  operators: number;
  active_offers: number;
  orders: Record<OrderStatus, number>;
};

export type OfferSort = 'price' | 'rating' | 'capacity';

export type OfferFilter = {
  q?: string | undefined;
  arch?: string | undefined;
  min_vcpus?: number | undefined;
  min_memory_mb?: number | undefined;
  max_price?: number | undefined;
  tag?: string | undefined;
  sort?: OfferSort | undefined;
  mine?: boolean | undefined;
};

export type OfferInput = {
  node_id: string;
  title: string;
  description: string;
  tags: string[];
  usd_per_vcpu_hour: number;
  usd_per_gb_egress: number;
  usd_per_migration: number;
  max_vcpus: number;
  max_memory_mb: number;
  max_disk_gb: number;
};

export type OfferUpdate = Omit<OfferInput, 'node_id'>;

export type OrderInput = {
  offer_id: string;
  name: string;
  vcpus: number;
  memory_mb: number;
  disk_size_gb: number;
  image: string;
};

export type OperatorInput = {
  display_name: string;
  description?: string;
  contact_email?: string;
  stripe_account_id?: string;
};

export type OrderRole = 'buyer' | 'operator';

// MarketplaceApiError keeps the HTTP status so callers can tell "not
// registered" (404) from a real failure.
export class MarketplaceApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'MarketplaceApiError';
    this.status = status;
  }
}

// The marketplace routes answer failures with `{"error": "..."}`, so surface
// that message instead of the raw status when the body carries one.
async function describeFailure(response: Response, path: string): Promise<string> {
  const body = await response.text();

  if (body) {
    try {
      const parsed = JSON.parse(body) as { error?: unknown; message?: unknown };
      if (typeof parsed.error === 'string' && parsed.error) {
        return parsed.error;
      }
      if (typeof parsed.message === 'string' && parsed.message) {
        return parsed.message;
      }
    } catch {
      // Non-JSON bodies fall through to the raw text.
    }

    return body;
  }

  return `Request failed for ${path} (HTTP ${response.status})`;
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const token = authService.getToken();
  const response = await fetch(buildApiUrl(path), {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...(options.headers || {}),
    },
  });

  if (!response.ok) {
    throw new MarketplaceApiError(await describeFailure(response, path), response.status);
  }

  return response.json() as Promise<T>;
}

function listOf<T>(payload: Record<string, unknown> | null, key: string): T[] {
  const value = payload?.[key];
  return Array.isArray(value) ? (value as T[]) : [];
}

// The operators, offers, orders and payouts lists are paged: ?limit= (1..500,
// server default 50) and ?offset=; each answer adds limit, offset, has_more.
export const MARKETPLACE_PAGE_SIZE = 50;
export const MARKETPLACE_PAGE_MAX = 500;

export type ListPage<T> = {
  items: T[];
  offset: number;
  hasMore: boolean;
};

function pageOf<T>(payload: Record<string, unknown> | null, key: string, offset: number): ListPage<T> {
  return {
    items: listOf<T>(payload, key),
    offset: typeof payload?.offset === 'number' ? payload.offset : offset,
    hasMore: payload?.has_more === true,
  };
}

// pagedPath appends limit and offset to a path that may already carry a query.
function pagedPath(path: string, offset: number, limit: number): string {
  const separator = path.includes('?') ? '&' : '?';
  return `${path}${separator}limit=${limit}&offset=${offset}`;
}

async function fetchPage<T>(path: string, key: string, offset: number, limit: number): Promise<ListPage<T>> {
  return pageOf<T>(await request<Record<string, unknown> | null>(pagedPath(path, offset, limit)), key, offset);
}

// fetchAll walks every page of a list (for pickers that need the whole set).
async function fetchAll<T>(path: string, key: string): Promise<T[]> {
  const all: T[] = [];
  for (;;) {
    const page = await fetchPage<T>(path, key, all.length, MARKETPLACE_PAGE_MAX);
    all.push(...page.items);
    if (!page.hasMore || page.items.length === 0) return all;
  }
}

function post<T>(path: string, body?: unknown): Promise<T> {
  return request<T>(path, {
    method: 'POST',
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  });
}

function put<T>(path: string, body: unknown): Promise<T> {
  return request<T>(path, { method: 'PUT', body: JSON.stringify(body) });
}

const id = encodeURIComponent;

// offerQuery renders a filter as the GET /offers query string; empty and
// unset fields are omitted.
export function offerQuery(filter: OfferFilter = {}): string {
  const params = new URLSearchParams();
  if (filter.q) params.set('q', filter.q);
  if (filter.arch) params.set('arch', filter.arch);
  if (filter.min_vcpus && filter.min_vcpus > 0) params.set('min_vcpus', String(filter.min_vcpus));
  if (filter.min_memory_mb && filter.min_memory_mb > 0) params.set('min_memory_mb', String(filter.min_memory_mb));
  // 0 is a real ceiling: only free offers.
  if (filter.max_price !== undefined && Number.isFinite(filter.max_price) && filter.max_price >= 0) {
    params.set('max_price', String(filter.max_price));
  }
  if (filter.tag) params.set('tag', filter.tag);
  if (filter.sort) params.set('sort', filter.sort);
  if (filter.mine) params.set('mine', '1');
  const query = params.toString();
  return query ? `?${query}` : '';
}

export const marketplaceApi = {
  // Operators
  registerOperator: (body: OperatorInput) => post<MarketplaceOperator>(`${BASE}/operators`, body),
  // getOperatorProfile answers null when the caller's organization has not
  // registered as an operator (404).
  getOperatorProfile: async (): Promise<MarketplaceOperator | null> => {
    try {
      return await request<MarketplaceOperator>(`${BASE}/operators/me`);
    } catch (error) {
      if (error instanceof MarketplaceApiError && error.status === 404) {
        return null;
      }
      throw error;
    }
  },
  updateOperatorProfile: (body: OperatorInput) => put<MarketplaceOperator>(`${BASE}/operators/me`, body),
  listOperators: (offset = 0, limit = MARKETPLACE_PAGE_SIZE) =>
    fetchPage<MarketplaceOperator>(`${BASE}/operators`, 'operators', offset, limit),
  // listAllOperators reads every page (node assignment and payout lookups need the whole set).
  listAllOperators: () => fetchAll<MarketplaceOperator>(`${BASE}/operators`, 'operators'),
  setOperatorStatus: (orgId: string, status: OperatorStatus) =>
    put<MarketplaceOperator>(`${BASE}/operators/${id(orgId)}/status`, { status }),

  // Nodes
  listNodes: async (): Promise<MarketplaceNode[]> =>
    listOf<MarketplaceNode>(await request<Record<string, unknown> | null>(`${BASE}/nodes`), 'nodes'),
  assignNode: (nodeId: string, operatorOrganizationId: string) =>
    put<unknown>(`${BASE}/nodes/${id(nodeId)}`, { operator_organization_id: operatorOrganizationId }),

  // Offers
  listOffers: (filter: OfferFilter = {}, offset = 0, limit = MARKETPLACE_PAGE_SIZE) =>
    fetchPage<Offer>(`${BASE}/offers${offerQuery(filter)}`, 'offers', offset, limit),
  getOffer: (offerId: string) => request<Offer>(`${BASE}/offers/${id(offerId)}`),
  createOffer: (body: OfferInput) => post<Offer>(`${BASE}/offers`, body),
  updateOffer: (offerId: string, body: OfferUpdate) => put<Offer>(`${BASE}/offers/${id(offerId)}`, body),
  setOfferStatus: (offerId: string, status: OfferStatus) =>
    post<Offer>(`${BASE}/offers/${id(offerId)}/status`, { status }),

  // Orders
  createOrder: (body: OrderInput) => post<Order>(`${BASE}/orders`, body),
  listOrders: (role: OrderRole = 'buyer', offset = 0, limit = MARKETPLACE_PAGE_SIZE) =>
    fetchPage<Order>(`${BASE}/orders?role=${role}`, 'orders', offset, limit),
  getOrder: (orderId: string) => request<Order>(`${BASE}/orders/${id(orderId)}`),
  stopOrder: (orderId: string) => post<Order>(`${BASE}/orders/${id(orderId)}/stop`),
  startOrder: (orderId: string) => post<Order>(`${BASE}/orders/${id(orderId)}/start`),
  cancelOrder: (orderId: string) => post<Order>(`${BASE}/orders/${id(orderId)}/cancel`),
  reviewOrder: (orderId: string, rating: number, comment: string) =>
    post<unknown>(`${BASE}/orders/${id(orderId)}/review`, { rating, comment }),

  // Payouts and earnings
  generatePayouts: async (): Promise<Payout[]> =>
    listOf<Payout>(await post<Record<string, unknown> | null>(`${BASE}/payouts/generate`), 'payouts'),
  listPayouts: (offset = 0, limit = MARKETPLACE_PAGE_SIZE) =>
    fetchPage<Payout>(`${BASE}/payouts`, 'payouts', offset, limit),
  payPayout: (payoutId: string, reference?: string) =>
    post<Payout>(`${BASE}/payouts/${id(payoutId)}/pay`, reference ? { reference } : {}),
  getEarnings: () => request<Earnings>(`${BASE}/earnings`),
  getAdminStats: () => request<AdminStats>(`${BASE}/admin/stats`),
};

// formatCents renders an integer-cents money value as USD.
export function formatCents(cents: number | null | undefined): string {
  if (typeof cents !== 'number' || !Number.isFinite(cents)) {
    return '—';
  }
  return (cents / 100).toLocaleString('en-US', { style: 'currency', currency: 'USD' });
}

// formatPrice renders a per-unit USD price with four decimals ($0.0270).
export function formatPrice(usd: number | null | undefined): string {
  if (typeof usd !== 'number' || !Number.isFinite(usd)) {
    return '—';
  }
  return `$${usd.toFixed(4)}`;
}

export function formatMemory(mb: number | null | undefined): string {
  if (typeof mb !== 'number' || !Number.isFinite(mb)) {
    return '—';
  }
  return mb >= 1024 ? `${(mb / 1024).toLocaleString('en-US', { maximumFractionDigits: 1 })} GB` : `${mb} MB`;
}

export function formatThroughput(bps: number): string {
  if (bps >= 1e9) return `${(bps / 1e9).toFixed(2)} Gbit/s`;
  if (bps >= 1e6) return `${(bps / 1e6).toFixed(1)} Mbit/s`;
  if (bps >= 1e3) return `${(bps / 1e3).toFixed(1)} kbit/s`;
  return `${Math.round(bps)} bit/s`;
}

export function formatDate(value: string | null | undefined): string {
  if (!value) return '—';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toISOString().slice(0, 10);
}
