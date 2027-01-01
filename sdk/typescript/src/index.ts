/**
 * NovaCron TypeScript SDK
 *
 * Clients of the NovaCron api-server REST API: the compute fabric and its
 * billing (FabricClient) and the compute marketplace (MarketplaceClient).
 */

export {
  // Errors
  DWCPError,
  ConnectionError,
  AuthenticationError,
  TimeoutError,
} from './errors';

export {
  // Fabric client
  FabricClient,
  FabricClientConfig,
  FabricAPIError,
  DEFAULT_FABRIC_TIMEOUT,
  LIST_PAGE_LIMIT,
  TRUSTED_OPERATOR_HEADER,

  // Fabric inventory
  FabricNode,
  FabricLink,
  FabricLinkDirection,

  // Fabric jobs
  FabricJob,
  FabricJobRequest,
  FabricJobSubmission,
  FabricJobStatus,
  FabricJobLogs,
  FabricJobCancelResult,
  FabricPlacement,

  // Transfers
  Transfer,
  TransferRequest,
  TransferSubmission,
  TransferStatus,
  TransferKind,
  TransferCompression,
  TransferDecisionInputs,

  // Usage and invoices
  FabricUsageSummary,
  FabricUsageTotals,
  FabricUsageRates,
  Invoice,
  InvoiceLine,
} from './fabric';

export {
  // Marketplace client
  MarketplaceClient,
  MarketplaceClientConfig,

  // Offers
  MarketplaceOffer,
  MarketplaceOfferNode,
  MarketplaceOfferLink,
  MarketplaceOfferStatus,
  MarketplaceOfferFilter,
  MarketplaceReview,

  // Orders
  MarketplaceOrder,
  MarketplaceOrderRequest,
  MarketplaceOrderStatus,
  MarketplaceOrderRole,

  // Earnings
  MarketplaceEarnings,
  MarketplaceOfferEarnings,
  MarketplaceMonthlyEarnings,
} from './marketplace';

// Version
export const VERSION = '3.0.0';
