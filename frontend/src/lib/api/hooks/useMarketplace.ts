import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import {
  marketplaceApi,
  type OfferFilter,
  type OfferInput,
  type OfferStatus,
  type OfferUpdate,
  type OperatorInput,
  type OperatorStatus,
  type OrderInput,
  type OrderRole,
} from '@/lib/api/marketplace';

// Every marketplace query key starts with 'marketplace' so a mutation can
// invalidate the whole surface with one call.
const ROOT = ['marketplace'] as const;
const STALE_TIME = 10_000;

export const marketplaceKeys = {
  all: ROOT,
  offers: (filter: OfferFilter) => [...ROOT, 'offers', filter] as const,
  offer: (id: string) => [...ROOT, 'offer', id] as const,
  orders: (role: OrderRole) => [...ROOT, 'orders', role] as const,
  operator: () => [...ROOT, 'operator', 'me'] as const,
  operators: () => [...ROOT, 'operators'] as const,
  earnings: () => [...ROOT, 'earnings'] as const,
  payouts: () => [...ROOT, 'payouts'] as const,
  nodes: () => [...ROOT, 'nodes'] as const,
  adminStats: () => [...ROOT, 'admin', 'stats'] as const,
};

export function useOffers(filter: OfferFilter) {
  return useQuery({
    queryKey: marketplaceKeys.offers(filter),
    queryFn: () => marketplaceApi.listOffers(filter),
    staleTime: STALE_TIME,
    // Keep the current cards on screen while a changed filter loads.
    keepPreviousData: true,
  });
}

export function useOffer(id: string) {
  return useQuery({
    queryKey: marketplaceKeys.offer(id),
    queryFn: () => marketplaceApi.getOffer(id),
    staleTime: STALE_TIME,
    enabled: Boolean(id),
  });
}

export function useOrders(role: OrderRole, enabled = true) {
  return useQuery({
    queryKey: marketplaceKeys.orders(role),
    queryFn: () => marketplaceApi.listOrders(role),
    staleTime: STALE_TIME,
    enabled,
  });
}

export function useOperatorProfile() {
  return useQuery({
    queryKey: marketplaceKeys.operator(),
    queryFn: () => marketplaceApi.getOperatorProfile(),
    staleTime: STALE_TIME,
  });
}

export function useOperators(enabled = true) {
  return useQuery({
    queryKey: marketplaceKeys.operators(),
    queryFn: () => marketplaceApi.listOperators(),
    staleTime: STALE_TIME,
    enabled,
  });
}

export function useEarnings(enabled = true) {
  return useQuery({
    queryKey: marketplaceKeys.earnings(),
    queryFn: () => marketplaceApi.getEarnings(),
    staleTime: STALE_TIME,
    enabled,
  });
}

export function usePayouts(enabled = true) {
  return useQuery({
    queryKey: marketplaceKeys.payouts(),
    queryFn: () => marketplaceApi.listPayouts(),
    staleTime: STALE_TIME,
    enabled,
  });
}

export function useMarketplaceNodes(enabled = true) {
  return useQuery({
    queryKey: marketplaceKeys.nodes(),
    queryFn: () => marketplaceApi.listNodes(),
    staleTime: STALE_TIME,
    enabled,
  });
}

export function useAdminStats() {
  return useQuery({
    queryKey: marketplaceKeys.adminStats(),
    queryFn: () => marketplaceApi.getAdminStats(),
    staleTime: STALE_TIME,
  });
}

// useMarketplaceMutation runs one marketplace write and invalidates every
// marketplace query once it settles successfully.
function useMarketplaceMutation<TVars, TResult>(fn: (vars: TVars) => Promise<TResult>) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: fn,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ROOT }),
  });
}

export function useRegisterOperator() {
  return useMarketplaceMutation((body: OperatorInput) => marketplaceApi.registerOperator(body));
}

export function useUpdateOperatorProfile() {
  return useMarketplaceMutation((body: OperatorInput) => marketplaceApi.updateOperatorProfile(body));
}

export function useSetOperatorStatus() {
  return useMarketplaceMutation((vars: { orgId: string; status: OperatorStatus }) =>
    marketplaceApi.setOperatorStatus(vars.orgId, vars.status),
  );
}

export function useAssignNode() {
  return useMarketplaceMutation((vars: { nodeId: string; operatorOrganizationId: string }) =>
    marketplaceApi.assignNode(vars.nodeId, vars.operatorOrganizationId),
  );
}

export function useCreateOffer() {
  return useMarketplaceMutation((body: OfferInput) => marketplaceApi.createOffer(body));
}

export function useUpdateOffer() {
  return useMarketplaceMutation((vars: { id: string; body: OfferUpdate }) =>
    marketplaceApi.updateOffer(vars.id, vars.body),
  );
}

export function useSetOfferStatus() {
  return useMarketplaceMutation((vars: { id: string; status: OfferStatus }) =>
    marketplaceApi.setOfferStatus(vars.id, vars.status),
  );
}

export function useCreateOrder() {
  return useMarketplaceMutation((body: OrderInput) => marketplaceApi.createOrder(body));
}

export type OrderAction = 'stop' | 'start' | 'cancel';

export function useOrderAction() {
  return useMarketplaceMutation((vars: { id: string; action: OrderAction }) => {
    switch (vars.action) {
      case 'stop':
        return marketplaceApi.stopOrder(vars.id);
      case 'start':
        return marketplaceApi.startOrder(vars.id);
      default:
        return marketplaceApi.cancelOrder(vars.id);
    }
  });
}

export function useReviewOrder() {
  return useMarketplaceMutation((vars: { id: string; rating: number; comment: string }) =>
    marketplaceApi.reviewOrder(vars.id, vars.rating, vars.comment),
  );
}

export function useGeneratePayouts() {
  return useMarketplaceMutation((_vars: void) => marketplaceApi.generatePayouts());
}

export function usePayPayout() {
  return useMarketplaceMutation((vars: { id: string; reference?: string | undefined }) =>
    marketplaceApi.payPayout(vars.id, vars.reference),
  );
}
