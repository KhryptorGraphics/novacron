'use client';

import { Loader2 } from 'lucide-react';

import { Button } from '@/components/ui/button';

type LoadMoreButtonProps = {
  /** Another page exists on the server. */
  hasMore: boolean;
  /** The next page is being fetched. */
  loading: boolean;
  onLoadMore: () => unknown;
  /** Button text, e.g. "Load more offers". */
  label: string;
};

/**
 * Appends the next page of a paged list (limit/offset/has_more). Renders
 * nothing once the last page is loaded.
 */
export function LoadMoreButton({ hasMore, loading, onLoadMore, label }: LoadMoreButtonProps) {
  if (!hasMore) return null;
  return (
    <div className="mt-4 flex justify-center">
      <Button variant="outline" onClick={() => void onLoadMore()} disabled={loading}>
        {loading ? <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" /> : null}
        {label}
      </Button>
    </div>
  );
}
