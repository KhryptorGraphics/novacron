/**
 * DWCP TypeScript SDK - Compute Marketplace
 *
 * Operators sell capacity on their fabric nodes as offers; an order creates a
 * KVM guest on the offer's node, billed at the offer's prices and paid out to
 * the operator less the platform fee. All routes live under /api/marketplace
 * and share FabricClient's transport (auth, timeouts, FabricAPIError).
 */

import { APIClientBase, FabricClientConfig, LIST_PAGE_LIMIT } from './fabric';

// Same settings as FabricClient: baseUrl, token or email/password, timeout.
export type MarketplaceClientConfig = FabricClientConfig;

const MARKETPLACE_BASE = '/api/marketplace';

// Live capacity of the node an offer sells.
export interface MarketplaceOfferNode {
  arch: string;
  cores: number;
  mem_total_mb: number;
  mem_available_mb: number;
  storage_free_gb: number;
  reachable: boolean;
}

// Measured link from the catalog node to the offer's node; a half that was not
// measured is absent.
export interface MarketplaceOfferLink {
  rtt_ms?: number;
  throughput_bps?: number;
}

export interface MarketplaceReview {
  rating: number;
  comment: string;
  created_at: string;
}

export type MarketplaceOfferStatus = 'draft' | 'active' | 'paused' | 'retired';

// Capacity an operator sells on one fabric node. node is null when the node
// reports no capacity; link is null until the link has been measured.
export interface MarketplaceOffer {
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
  status: MarketplaceOfferStatus;
  created_at: string;
  updated_at: string;
  node: MarketplaceOfferNode | null;
  link: MarketplaceOfferLink | null;
  rating_avg: number;
  rating_count: number;
  /** Newest reviews; present on getOffer only. */
  reviews?: MarketplaceReview[];
}

// Offer list filters; unset fields are not sent.
export interface MarketplaceOfferFilter {
  q?: string;
  arch?: string;
  min_vcpus?: number;
  min_memory_mb?: number;
  max_price?: number;
  tag?: string;
  sort?: 'price' | 'rating' | 'capacity';
  /** Only the caller's own offers, in any status. */
  mine?: boolean;
}

// Payload that buys a KVM guest on an offer.
export interface MarketplaceOrderRequest {
  offer_id: string;
  name: string;
  vcpus: number;
  memory_mb: number;
  disk_size_gb: number;
  image?: string;
}

export type MarketplaceOrderStatus =
  | 'provisioning'
  | 'active'
  | 'completed'
  | 'cancelled'
  | 'failed';

// One purchase: the guest it created and the price snapshot it is billed at.
export interface MarketplaceOrder {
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
  /** "" until the guest has been created. */
  vm_id: string;
  usd_per_vcpu_hour: number;
  usd_per_gb_egress: number;
  usd_per_migration: number;
  take_rate: number;
  status: MarketplaceOrderStatus;
  error: string;
  reviewed: boolean;
  created_at: string;
  started_at: string | null;
  ended_at: string | null;
  /** Live guest state; "unreachable" when its node cannot be asked. */
  vm_state?: string;
}

export type MarketplaceOrderRole = 'buyer' | 'operator';

export interface MarketplaceOfferEarnings {
  offer_id: string;
  title: string;
  gross_cents: number;
  net_cents: number;
  orders: number;
}

export interface MarketplaceMonthlyEarnings {
  /** YYYY-MM */
  month: string;
  gross_cents: number;
  net_cents: number;
}

// An operator's money at each stage, in US cents: on open invoices (pending),
// on paid invoices or accrued payouts (accrued), and paid out.
export interface MarketplaceEarnings {
  pending_cents: number;
  accrued_cents: number;
  paid_cents: number;
  by_offer: MarketplaceOfferEarnings[];
  monthly: MarketplaceMonthlyEarnings[];
}

// Marketplace client: browse offers, buy and cancel orders, read earnings.
export class MarketplaceClient extends APIClientBase {
  // Every active offer of active operators (or the caller's own with mine),
  // reading every page.
  async listOffers(filter: MarketplaceOfferFilter = {}): Promise<MarketplaceOffer[]> {
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(filter)) {
      if (value === undefined || value === '' || value === false) {
        continue;
      }
      params.set(key, value === true ? '1' : String(value));
    }
    const query = params.toString();

    return this.listAll<MarketplaceOffer>(
      `${MARKETPLACE_BASE}/offers${query ? `?${query}` : ''}`,
      'offers',
      LIST_PAGE_LIMIT
    );
  }

  // One offer with its newest reviews.
  async getOffer(id: string): Promise<MarketplaceOffer> {
    return this.request<MarketplaceOffer>(
      'GET',
      `${MARKETPLACE_BASE}/offers/${encodeURIComponent(id)}`
    );
  }

  // Buy a guest on an offer; resolves once the guest is created and started.
  async createOrder(req: MarketplaceOrderRequest, timeout?: number): Promise<MarketplaceOrder> {
    return this.request<MarketplaceOrder>('POST', `${MARKETPLACE_BASE}/orders`, req, {
      timeout: this.vmCallTimeout(timeout),
    });
  }

  // The caller's purchases (buyer, the default) or the orders placed on the
  // caller's offers (operator), each with its live VM state; every page.
  async listOrders(role?: MarketplaceOrderRole): Promise<MarketplaceOrder[]> {
    const query = role ? `?role=${encodeURIComponent(role)}` : '';
    return this.listAll<MarketplaceOrder>(`${MARKETPLACE_BASE}/orders${query}`, 'orders', LIST_PAGE_LIMIT);
  }

  // Delete an active order's guest and end the order.
  async cancelOrder(id: string, timeout?: number): Promise<MarketplaceOrder> {
    return this.request<MarketplaceOrder>(
      'POST',
      `${MARKETPLACE_BASE}/orders/${encodeURIComponent(id)}/cancel`,
      undefined,
      { timeout: this.vmCallTimeout(timeout) }
    );
  }

  // The caller's operator earnings.
  async earnings(): Promise<MarketplaceEarnings> {
    return this.request<MarketplaceEarnings>('GET', `${MARKETPLACE_BASE}/earnings`);
  }
}
