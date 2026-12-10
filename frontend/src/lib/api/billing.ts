import { buildApiUrl } from '@/lib/api/origin';
import { authService } from '@/lib/auth';

// Invoices mirror backend/cmd/api-server/billing_invoices.go: a numbered,
// priced document for one organization and one period, with optional payment
// provenance (a Stripe checkout URL, or a manual reference).

export type InvoiceLine = {
  kind: 'egress' | 'vcpu' | 'job' | 'migration' | 'marketplace';
  description: string;
  quantity: number;
  unit: string;
  unit_price_usd: number;
  amount_cents: number;
  fee_cents?: number;
  order_id?: string;
  offer_id?: string;
  operator_organization_id?: string;
};

export type Invoice = {
  id: string;
  number: string;
  organization_id: string;
  period_start: string;
  period_end: string;
  currency: string;
  total_cents: number;
  status: 'open' | 'paid' | 'void';
  payment_provider?: string;
  payment_reference?: string;
  payment_url?: string;
  issued_at: string;
  paid_at?: string;
  lines?: InvoiceLine[];
};

export type GenerateInvoicesResult = {
  invoices: { invoice_id: string; created: boolean }[];
  skipped: { organization_id: string; reason: string }[];
  failed?: { organization_id: string; error: string }[];
  collected: Record<string, PeerCollectResult>;
};

// BillingApiError keeps the HTTP status so callers can tell "not open" (409)
// from a real failure and refresh instead of retrying.
export class BillingApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'BillingApiError';
    this.status = status;
  }
}

// UsageEvent mirrors one persisted row served by GET /api/billing/usage
// (backend/cmd/api-server/billing_usage.go usageEvent).
export type UsageEvent = {
  organization_id: string;
  user_id?: string;
  event_type: string;
  vm_id?: string;
  job_id?: string;
  source_node_id?: string;
  target_node_id?: string;
  quantity: number;
  unit: string;
  metadata?: Record<string, unknown>;
  occurred_at: string;
};

// PeerCollectResult mirrors peerCollectResult: one node's collection outcome.
// Skipped events were refused by validation and named in rejected.
export type PeerCollectResult = {
  imported: number;
  skipped?: number;
  rejected?: string[];
  error?: string;
};

// The billing routes answer failures with `{"error": "..."}`, so surface that
// message instead of the raw status when the body carries one.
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
    throw new BillingApiError(await describeFailure(response, path), response.status);
  }

  return response.json() as Promise<T>;
}

export const INVOICE_PAGE_SIZE = 50;
export const USAGE_EVENT_PAGE_SIZE = 100;

export type UsageEventPage = {
  items: UsageEvent[];
  offset: number;
  hasMore: boolean;
};

export type InvoicePage = {
  items: Invoice[];
  offset: number;
  hasMore: boolean;
};

export const billingApi = {
  // GET /api/billing/invoices is paged: ?limit= (1..500, default 50) and
  // ?offset=; the answer adds limit, offset and has_more.
  listInvoices: async (
    options: { status?: string; offset?: number; limit?: number } = {},
  ): Promise<InvoicePage> => {
    const { status, offset = 0, limit = INVOICE_PAGE_SIZE } = options;
    const params = new URLSearchParams();
    if (status) params.set('status', status);
    params.set('limit', String(limit));
    params.set('offset', String(offset));
    const payload = await request<{ invoices?: Invoice[]; offset?: number; has_more?: boolean } | null>(
      `/api/billing/invoices?${params.toString()}`,
    );
    const invoices = payload?.invoices;
    return {
      items: Array.isArray(invoices) ? invoices : [],
      offset: typeof payload?.offset === 'number' ? payload.offset : offset,
      hasMore: payload?.has_more === true,
    };
  },

  // GET /api/billing/usage is paged: ?limit= (1..1000, default 100) and
  // ?offset=; the answer adds limit, offset and has_more.
  listUsageEvents: async (options: { offset?: number; limit?: number } = {}): Promise<UsageEventPage> => {
    const { offset = 0, limit = USAGE_EVENT_PAGE_SIZE } = options;
    const params = new URLSearchParams();
    params.set('limit', String(limit));
    params.set('offset', String(offset));
    const payload = await request<{ events?: UsageEvent[]; offset?: number; has_more?: boolean } | null>(
      `/api/billing/usage?${params.toString()}`,
    );
    const events = payload?.events;
    return {
      items: Array.isArray(events) ? events : [],
      offset: typeof payload?.offset === 'number' ? payload.offset : offset,
      hasMore: payload?.has_more === true,
    };
  },

  // POST /api/billing/usage/collect pulls every peer's locally produced events
  // (admin only); one peer failing is reported per peer, never thrown as a
  // whole-run failure.
  collectUsage: () => request<Record<string, PeerCollectResult>>('/api/billing/usage/collect', { method: 'POST' }),

  getInvoice: (id: string) => request<Invoice>(`/api/billing/invoices/${encodeURIComponent(id)}`),
  payInvoice: (id: string) =>
    request<{ payment_url: string }>(`/api/billing/invoices/${encodeURIComponent(id)}/pay`, {
      method: 'POST',
    }),
  generateInvoices: (body: { org_id?: string; period_start?: string; period_end?: string }) =>
    request<GenerateInvoicesResult>('/api/billing/invoices/generate', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  markPaid: (id: string, reference: string) =>
    request<Invoice>(`/api/billing/invoices/${encodeURIComponent(id)}/mark-paid`, {
      method: 'POST',
      body: JSON.stringify({ reference }),
    }),
  voidInvoice: (id: string) =>
    request<Invoice>(`/api/billing/invoices/${encodeURIComponent(id)}/void`, {
      method: 'POST',
    }),
};
