'use client';

import { useQuery } from '@tanstack/react-query';
import { Loader2 } from 'lucide-react';

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Badge, type BadgeProps } from '@/components/ui/badge';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import {
  formatDate,
  formatMemory,
  formatPrice,
  marketplaceApi,
  type Order,
  type OrderStatus,
} from '@/lib/api/marketplace';

const STATUS_VARIANT: Record<OrderStatus, BadgeProps['variant']> = {
  provisioning: 'outline',
  active: 'success',
  completed: 'secondary',
  cancelled: 'secondary',
  failed: 'destructive',
};

type OrderDetailDialogProps = {
  /** The order to show; null closes the dialog. */
  order: Order | null;
  onClose: () => void;
};

/**
 * OrderDetailDialog shows one order with its price snapshot, live VM state,
 * status timeline and stored error. The row that opened it already carries the
 * list's snapshot; the dialog refetches GET /api/marketplace/orders/{id} so the
 * state is current, and falls back to the snapshot if that request fails.
 */
export function OrderDetailDialog({ order, onClose }: OrderDetailDialogProps) {
  const detail = useQuery({
    queryKey: ['marketplace', 'order', order?.id ?? ''],
    queryFn: () => {
      if (!order) {
        throw new Error('no order selected');
      }
      return marketplaceApi.getOrder(order.id);
    },
    enabled: order !== null,
    staleTime: 10_000,
  });

  const view = detail.data ?? order;

  return (
    <Dialog open={order !== null} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[85vh] max-w-2xl overflow-y-auto">
        <DialogHeader>
          <DialogTitle>{view?.name ?? 'Order'}</DialogTitle>
          <DialogDescription>
            {view ? `${view.offer_title} on ${view.node_id}` : ''}
          </DialogDescription>
        </DialogHeader>

        {detail.isError ? (
          <Alert variant="destructive">
            <AlertTitle>Live order refresh failed</AlertTitle>
            <AlertDescription>
              Showing the last list snapshot. {detail.error instanceof Error ? detail.error.message : 'unknown error'}
            </AlertDescription>
          </Alert>
        ) : null}

        {detail.isLoading && !detail.data ? (
          <p className="flex items-center text-sm text-muted-foreground">
            <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" />
            Refreshing the order…
          </p>
        ) : null}

        {view ? (
          <>
            <div className="flex flex-wrap items-center gap-3">
              <Badge variant={STATUS_VARIANT[view.status] ?? 'outline'}>{view.status}</Badge>
              <span className="text-sm text-muted-foreground">
                VM state: <span className="font-mono text-foreground">{view.vm_state || 'unknown'}</span>
                {view.vm_state_stale ? ' (stored; the node did not answer)' : ''}
              </span>
              <span className="text-sm text-muted-foreground">
                {view.reviewed ? 'Reviewed' : 'Not reviewed yet'}
              </span>
            </div>

            {view.error ? (
              <Alert variant="destructive">
                <AlertTitle>Order error</AlertTitle>
                <AlertDescription>{view.error}</AlertDescription>
              </Alert>
            ) : null}

            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Field</TableHead>
                  <TableHead>Value</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                <TableRow>
                  <TableCell className="text-muted-foreground">Size</TableCell>
                  <TableCell>
                    {view.vcpus} vCPU · {formatMemory(view.memory_mb)} · {view.disk_gb} GB disk
                  </TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="text-muted-foreground">Image</TableCell>
                  <TableCell className="font-mono text-xs">{view.image || 'provider default'}</TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="text-muted-foreground">VM id</TableCell>
                  <TableCell className="font-mono text-xs">{view.vm_id || '—'}</TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="text-muted-foreground">Created</TableCell>
                  <TableCell>{formatDate(view.created_at)}</TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="text-muted-foreground">Started</TableCell>
                  <TableCell>{formatDate(view.started_at)}</TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="text-muted-foreground">Ended</TableCell>
                  <TableCell>{formatDate(view.ended_at)}</TableCell>
                </TableRow>
              </TableBody>
            </Table>

            <div className="space-y-2">
              <h3 className="text-sm font-medium">Price snapshot</h3>
              <p className="text-xs text-muted-foreground">
                Prices fixed when the order was placed; later offer edits do not change them.
              </p>
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Meter</TableHead>
                    <TableHead className="text-right">Rate (USD)</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  <TableRow>
                    <TableCell>vCPU hour</TableCell>
                    <TableCell className="text-right font-mono">{formatPrice(view.usd_per_vcpu_hour)}</TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell>GB egress</TableCell>
                    <TableCell className="text-right font-mono">{formatPrice(view.usd_per_gb_egress)}</TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell>Migration</TableCell>
                    <TableCell className="text-right font-mono">{formatPrice(view.usd_per_migration)}</TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell>Platform take rate</TableCell>
                    <TableCell className="text-right font-mono">{(view.take_rate * 100).toFixed(2)}%</TableCell>
                  </TableRow>
                </TableBody>
              </Table>
            </div>
          </>
        ) : null}
      </DialogContent>
    </Dialog>
  );
}
