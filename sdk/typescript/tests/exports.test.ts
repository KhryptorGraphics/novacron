/**
 * Package entry point: the fabric surface must be importable from the SDK root
 * (@novacron/dwcp-sdk), not only from its module path.
 */

import * as sdk from '../src/index';
import type {
  FabricUsageRates,
  FabricUsageSummary,
  FabricUsageTotals,
  Invoice,
  InvoiceLine,
} from '../src/index';
import { FabricAPIError, FabricClient } from '../src/fabric';
import { MarketplaceClient } from '../src/marketplace';

// Type-checked by ts-jest: a type missing from the root fails the suite.
export type RootResultTypes = [
  FabricUsageSummary,
  FabricUsageTotals,
  FabricUsageRates,
  Invoice,
  InvoiceLine,
];

describe('package exports', () => {
  it('exposes the fabric client, error, constants and result types', () => {
    expect(sdk.FabricClient).toBe(FabricClient);
    expect(sdk.FabricAPIError).toBe(FabricAPIError);
    expect(sdk.DEFAULT_FABRIC_TIMEOUT).toBe(60000);
    expect(sdk.LIST_PAGE_LIMIT).toBe(500);
    expect(sdk.TRUSTED_OPERATOR_HEADER).toBe('X-NovaCron-Trusted-Operator');
  });

  it('exposes the marketplace client', () => {
    expect(sdk.MarketplaceClient).toBe(MarketplaceClient);
  });
});