'use client';

import { useInfiniteQuery } from '@tanstack/react-query';
import { listVMs, type ListVMsParams } from '../vms';
import type { VM } from '../types';

type ParsedPage = {
  items: VM[];
  offset: number;
  hasMore: boolean;
  error: Error | null;
};

// GET /vms answers {vms, limit, offset, has_more}. apiGet never throws: a
// failure comes back as { data: null, error }, which is surfaced as the
// page's error instead of an empty inventory. A bare array or a { data }
// envelope (older servers, test doubles) is read as one complete page.
function parsePage(payload: unknown, offset: number): ParsedPage {
  if (Array.isArray(payload)) {
    return { items: payload as VM[], offset, hasMore: false, error: null };
  }
  if (typeof payload === 'object' && payload !== null) {
    const body = payload as Record<string, unknown>;
    if (Array.isArray(body.vms)) {
      return {
        items: body.vms as VM[],
        offset: typeof body.offset === 'number' ? body.offset : offset,
        hasMore: body.has_more === true,
        error: null,
      };
    }
    if (Array.isArray(body.data)) {
      return { items: body.data as VM[], offset, hasMore: false, error: null };
    }
    const err = body.error as { message?: string; code?: string } | null | undefined;
    if (err) {
      return {
        items: [],
        offset,
        hasMore: false,
        error: new Error(err.message || err.code || 'Failed to load virtual machines'),
      };
    }
  }
  return { items: [], offset, hasMore: false, error: null };
}

export type VMList = {
  items: VM[];
  hasMore: boolean;
  loadMore: () => Promise<unknown>;
  isLoadingMore: boolean;
  isLoading: boolean;
  error: Error | null;
};

/**
 * Pages through GET /vms. `items` holds every page loaded so far; while
 * `hasMore` is true, `loadMore()` fetches the next `limit` VMs.
 */
export function useVMs(params: ListVMsParams = {}): VMList {
  const { limit, state, q } = params;
  const query = useInfiniteQuery({
    queryKey: ['vms', { limit, state, q }],
    initialPageParam: 0,
    queryFn: async ({ pageParam: offset }) =>
      parsePage(await listVMs({ limit, state, q, offset }), offset),
    getNextPageParam: (last: ParsedPage) =>
      last.hasMore && !last.error ? last.offset + last.items.length : undefined,
    staleTime: 5_000,
  });

  const pages = query.data?.pages ?? [];
  const items = pages.flatMap((page) => page.items);
  const pageError = pages.find((page) => page.error)?.error ?? null;

  return {
    items,
    hasMore: Boolean(query.hasNextPage),
    loadMore: () => query.fetchNextPage(),
    isLoadingMore: query.isFetchingNextPage,
    isLoading: query.isPending,
    error: (query.error as Error | null) ?? pageError,
  };
}
