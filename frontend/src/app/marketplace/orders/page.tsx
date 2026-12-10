'use client';

export const dynamic = 'force-dynamic';

import { useState } from 'react';
import Link from 'next/link';
import { Loader2, ShoppingBag } from 'lucide-react';

import AuthGuard from '@/components/auth/AuthGuard';
import { LoadMoreButton } from '@/components/marketplace/LoadMoreButton';
import { OrderDetailDialog } from '@/components/marketplace/OrderDetailDialog';
import { RatingStars } from '@/components/marketplace/RatingStars';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Badge, type BadgeProps } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Label } from '@/components/ui/label';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Textarea } from '@/components/ui/textarea';
import { useToast } from '@/components/ui/use-toast';
import {
  useOperatorProfile,
  useOrderAction,
  useOrders,
  useReviewOrder,
  type OrderAction,
} from '@/lib/api/hooks/useMarketplace';
import { formatDate, formatMemory, type Order, type OrderRole, type OrderStatus } from '@/lib/api/marketplace';
import { isOperatorRole, useRole } from '@/lib/roles';

const MAX_COMMENT = 2000;

const STATUS_VARIANT: Record<OrderStatus, BadgeProps['variant']> = {
  provisioning: 'outline',
  active: 'success',
  completed: 'secondary',
  cancelled: 'secondary',
  failed: 'destructive',
};

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

type OrdersTableProps = {
  side: OrderRole;
  enabled: boolean;
  onDetails?: (order: Order) => void;
  onCancel?: (order: Order) => void;
  onReview?: (order: Order) => void;
};

function OrdersTable({ side, enabled, onDetails, onCancel, onReview }: OrdersTableProps) {
  const orders = useOrders(side, enabled);
  const action = useOrderAction();
  const { toast } = useToast();
  const buyer = side === 'buyer';

  const run = async (order: Order, kind: OrderAction) => {
    try {
      await action.mutateAsync({ id: order.id, action: kind });
      toast({ title: kind === 'stop' ? 'Guest stopped' : 'Guest started', description: order.name });
    } catch (err) {
      toast({ title: `Could not ${kind} ${order.name}`, description: errorText(err), variant: 'destructive' });
    }
  };

  if (orders.isLoading) {
    return (
      <div className="flex items-center py-6 text-sm text-muted-foreground">
        <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" />
        Loading orders…
      </div>
    );
  }
  const list = orders.data ?? [];
  const loadError = orders.isError ? (
    <Alert variant="destructive">
      <AlertTitle>Orders could not be loaded</AlertTitle>
      <AlertDescription>{errorText(orders.error)}</AlertDescription>
    </Alert>
  ) : null;
  if (list.length === 0 && loadError) {
    return loadError;
  }
  if (list.length === 0) {
    return (
      <div className="flex flex-col items-center gap-3 py-10 text-center">
        <ShoppingBag className="h-8 w-8 text-muted-foreground" aria-hidden="true" />
        <p className="text-sm text-muted-foreground">
          {buyer ? 'You have not ordered any capacity yet.' : 'No one has ordered from your offers yet.'}
        </p>
        {buyer ? (
          <Button asChild variant="outline">
            <Link href="/marketplace">Browse offers</Link>
          </Button>
        ) : null}
      </div>
    );
  }

  return (
    <div className="overflow-x-auto">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Name</TableHead>
            <TableHead>Offer</TableHead>
            <TableHead>Size</TableHead>
            <TableHead>Status</TableHead>
            <TableHead>VM state</TableHead>
            <TableHead>Started</TableHead>
            <TableHead className="text-right">Actions</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {list.map((order) => (
            <TableRow key={order.id}>
              <TableCell className="font-medium">{order.name}</TableCell>
              <TableCell>
                <Link href={`/marketplace/offers/${encodeURIComponent(order.offer_id)}`} className="hover:underline">
                  {order.offer_title}
                </Link>
                <span className="block text-xs text-muted-foreground">{order.node_id}</span>
              </TableCell>
              <TableCell className="whitespace-nowrap text-sm">
                {order.vcpus} vCPU · {formatMemory(order.memory_mb)} · {order.disk_gb} GB
              </TableCell>
              <TableCell>
                <Badge variant={STATUS_VARIANT[order.status] ?? 'outline'}>{order.status}</Badge>
                {order.status === 'failed' && order.error ? (
                  <span className="mt-1 block max-w-xs text-xs text-destructive">{order.error}</span>
                ) : null}
              </TableCell>
              <TableCell className="font-mono text-xs">{order.vm_state || '—'}</TableCell>
              <TableCell className="whitespace-nowrap text-sm">{formatDate(order.started_at)}</TableCell>
              <TableCell className="text-right">
                <div className="flex justify-end gap-2">
                  <Button size="sm" variant="outline" onClick={() => onDetails?.(order)}>
                    Details
                  </Button>
                  {buyer ? (
                    <>
                    {order.status === 'active' && order.vm_state !== 'unreachable' ? (
                      order.vm_state === 'running' ? (
                        <Button size="sm" variant="outline" disabled={action.isPending} onClick={() => void run(order, 'stop')}>
                          Stop
                        </Button>
                      ) : (
                        <Button size="sm" variant="outline" disabled={action.isPending} onClick={() => void run(order, 'start')}>
                          Start
                        </Button>
                      )
                    ) : null}
                    {order.status === 'active' ? (
                      <Button size="sm" variant="destructive" onClick={() => onCancel?.(order)}>
                        Cancel
                      </Button>
                    ) : null}
                    {order.started_at && (order.status === 'completed' || order.status === 'cancelled') && !order.reviewed ? (
                      <Button size="sm" onClick={() => onReview?.(order)}>
                        Review
                      </Button>
                    ) : null}
                    </>
                  ) : null}
                </div>
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      {loadError}
      <LoadMoreButton
        hasMore={orders.hasMore}
        loading={orders.isLoadingMore}
        onLoadMore={orders.loadMore}
        label="Load more orders"
      />
    </div>
  );
}

function OrdersBody() {
  const { toast } = useToast();
  // Only the operator role can hold an operator profile (the server answers 403
  // to others), so buyers without it never ask for one.
  // The role is read after mount; until then no profile request is made.
  const canSell = useRole(isOperatorRole) === true;
  const profile = useOperatorProfile(canSell);
  const action = useOrderAction();
  const review = useReviewOrder();
  const [cancelling, setCancelling] = useState<Order | null>(null);
  const [cancelError, setCancelError] = useState<string | null>(null);
  const [reviewing, setReviewing] = useState<Order | null>(null);
  const [detailOrder, setDetailOrder] = useState<Order | null>(null);
  const [rating, setRating] = useState(0);
  const [comment, setComment] = useState('');
  const [reviewError, setReviewError] = useState<string | null>(null);
  const isOperator = Boolean(profile.data);

  const openCancel = (order: Order) => {
    setCancelError(null);
    setCancelling(order);
  };

  const openReview = (order: Order) => {
    setRating(0);
    setComment('');
    setReviewError(null);
    setReviewing(order);
  };

  const confirmCancel = async () => {
    if (!cancelling) return;
    try {
      await action.mutateAsync({ id: cancelling.id, action: 'cancel' });
      toast({ title: 'Order cancelled', description: `${cancelling.name} has been deleted.` });
      setCancelling(null);
    } catch (err) {
      setCancelError(errorText(err));
    }
  };

  const submitReview = async () => {
    if (!reviewing) return;
    if (rating < 1) {
      setReviewError('Choose a rating from 1 to 5 stars.');
      return;
    }
    try {
      await review.mutateAsync({ id: reviewing.id, rating, comment: comment.trim() });
      toast({ title: 'Review posted', description: `Thanks for reviewing ${reviewing.offer_title}.` });
      setReviewing(null);
    } catch (err) {
      setReviewError(errorText(err));
    }
  };

  return (
    <div className="space-y-6 p-4 sm:p-6">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Marketplace orders</h1>
        <p className="text-muted-foreground">Guests you rented from operators, and orders placed on your own offers.</p>
      </div>

      <Tabs defaultValue="purchases">
        <TabsList>
          <TabsTrigger value="purchases">Purchases</TabsTrigger>
          {isOperator ? <TabsTrigger value="sales">Sales</TabsTrigger> : null}
        </TabsList>
        <TabsContent value="purchases">
          <Card>
            <CardHeader>
              <CardTitle>Purchases</CardTitle>
              <CardDescription>Orders placed by your organization. Live VM state is read from the hosting node.</CardDescription>
            </CardHeader>
            <CardContent>
              <OrdersTable side="buyer" enabled onDetails={setDetailOrder} onCancel={openCancel} onReview={openReview} />
            </CardContent>
          </Card>
        </TabsContent>
        {isOperator ? (
          <TabsContent value="sales">
            <Card>
              <CardHeader>
                <CardTitle>Sales</CardTitle>
                <CardDescription>Orders other organizations placed on your offers.</CardDescription>
              </CardHeader>
              <CardContent>
                <OrdersTable side="operator" enabled={isOperator} onDetails={setDetailOrder} />
              </CardContent>
            </Card>
          </TabsContent>
        ) : null}
      </Tabs>

      <Dialog open={cancelling !== null} onOpenChange={(open) => !open && setCancelling(null)}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Cancel {cancelling?.name}?</DialogTitle>
            <DialogDescription>
              The guest is deleted from {cancelling?.node_id} with its disk. Usage up to now is still billed.
            </DialogDescription>
          </DialogHeader>
          {cancelError ? (
            <Alert variant="destructive">
              <AlertTitle>Not cancelled</AlertTitle>
              <AlertDescription>{cancelError}</AlertDescription>
            </Alert>
          ) : null}
          <DialogFooter>
            <Button variant="outline" onClick={() => setCancelling(null)}>
              Keep order
            </Button>
            <Button variant="destructive" disabled={action.isPending} onClick={() => void confirmCancel()}>
              {action.isPending ? <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" /> : null}
              Cancel order
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <Dialog open={reviewing !== null} onOpenChange={(open) => !open && setReviewing(null)}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Review {reviewing?.offer_title}</DialogTitle>
            <DialogDescription>One review per order. It is shown on the offer page.</DialogDescription>
          </DialogHeader>
          <div className="space-y-4">
            {reviewError ? (
              <Alert variant="destructive">
                <AlertTitle>Review not posted</AlertTitle>
                <AlertDescription>{reviewError}</AlertDescription>
              </Alert>
            ) : null}
            <RatingStars value={rating} onChange={setRating} label="Your rating" size="md" />
            <div className="space-y-2">
              <Label htmlFor="review-comment">Comment (optional)</Label>
              <Textarea
                id="review-comment"
                rows={4}
                maxLength={MAX_COMMENT}
                value={comment}
                onChange={(e) => setComment(e.target.value)}
              />
              <p className="text-right text-xs text-muted-foreground">
                {comment.length} / {MAX_COMMENT}
              </p>
            </div>
          </div>
          <DialogFooter>
            <Button variant="outline" onClick={() => setReviewing(null)}>
              Close
            </Button>
            <Button disabled={review.isPending} onClick={() => void submitReview()}>
              {review.isPending ? <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" /> : null}
              Post review
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <OrderDetailDialog order={detailOrder} onClose={() => setDetailOrder(null)} />
    </div>
  );
}

export default function MarketplaceOrdersPage() {
  return (
    <AuthGuard>
      <OrdersBody />
    </AuthGuard>
  );
}
