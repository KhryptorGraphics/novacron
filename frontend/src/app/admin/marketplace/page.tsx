'use client';

export const dynamic = 'force-dynamic';

import { useState } from 'react';
import { Banknote, Loader2, Percent, ShoppingCart, Store, Users } from 'lucide-react';

import { LoadMoreButton } from '@/components/marketplace/LoadMoreButton';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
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
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { StatusIndicator } from '@/components/ui/status-indicator';
import { Switch } from '@/components/ui/switch';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { useToast } from '@/components/ui/use-toast';
import {
  useAdminStats,
  useAssignNode,
  useGeneratePayouts,
  useMarketplaceNodes,
  useAllOperators,
  useOperators,
  usePayPayout,
  usePayouts,
  useSetOperatorStatus,
} from '@/lib/api/hooks/useMarketplace';
import {
  formatCents,
  formatDate,
  formatMemory,
  type MarketplaceNode,
  type MarketplaceOperator,
  type OrderStatus,
  type Payout,
} from '@/lib/api/marketplace';

// Radix Select reserves the empty string, so "no operator" needs a sentinel.
const UNASSIGNED = '__unassigned__';
const ORDER_STATUSES: OrderStatus[] = ['provisioning', 'active', 'completed', 'cancelled', 'failed'];

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function StatCard({ title, value, icon }: { title: string; value: string; icon: React.ReactNode }) {
  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
        <CardTitle className="text-sm font-medium">{title}</CardTitle>
        {icon}
      </CardHeader>
      <CardContent>
        <div className="text-2xl font-bold">{value}</div>
      </CardContent>
    </Card>
  );
}

function NodesCard({ operators }: { operators: MarketplaceOperator[] }) {
  const { toast } = useToast();
  const nodes = useMarketplaceNodes();
  const assign = useAssignNode();

  const change = async (node: MarketplaceNode, value: string) => {
    const orgId = value === UNASSIGNED ? '' : value;
    try {
      await assign.mutateAsync({ nodeId: node.node_id, operatorOrganizationId: orgId });
      toast({
        title: orgId ? 'Node assigned' : 'Node unassigned',
        description: orgId
          ? `${node.node_id} → ${operators.find((o) => o.organization_id === orgId)?.display_name ?? orgId}`
          : node.node_id,
      });
    } catch (err) {
      toast({ title: `Could not change ${node.node_id}`, description: errorText(err), variant: 'destructive' });
    }
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle>Nodes</CardTitle>
        <CardDescription>Assign each fabric node to the operator allowed to sell it.</CardDescription>
      </CardHeader>
      <CardContent>
        {nodes.isError ? (
          <Alert variant="destructive">
            <AlertTitle>Nodes could not be loaded</AlertTitle>
            <AlertDescription>{errorText(nodes.error)}</AlertDescription>
          </Alert>
        ) : null}
        {nodes.isPending ? <p className="text-sm text-muted-foreground">Loading nodes…</p> : null}
        {nodes.isSuccess && nodes.data.length === 0 ? (
          <p className="text-sm text-muted-foreground">No fabric nodes are known.</p>
        ) : null}
        {nodes.data && nodes.data.length > 0 ? (
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Node</TableHead>
                  <TableHead>Capacity</TableHead>
                  <TableHead>Reachable</TableHead>
                  <TableHead className="min-w-[14rem]">Operator</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {nodes.data.map((node) => (
                  <TableRow key={node.node_id}>
                    <TableCell className="font-mono text-sm">{node.node_id}</TableCell>
                    <TableCell className="whitespace-nowrap text-sm">
                      {node.arch} · {node.cores} cores · {formatMemory(node.mem_available_mb)} free of{' '}
                      {formatMemory(node.mem_total_mb)}
                    </TableCell>
                    <TableCell>
                      <StatusIndicator variant={node.reachable ? 'success' : 'error'} size="sm">
                        {node.reachable ? 'Yes' : 'No'}
                      </StatusIndicator>
                    </TableCell>
                    <TableCell>
                      <Select
                        value={node.operator_organization_id ?? UNASSIGNED}
                        onValueChange={(value) => void change(node, value)}
                        disabled={assign.isPending}
                      >
                        <SelectTrigger aria-label={`Operator for ${node.node_id}`}>
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value={UNASSIGNED}>Unassigned</SelectItem>
                          {operators.map((operator) => (
                            <SelectItem key={operator.organization_id} value={operator.organization_id}>
                              {operator.display_name}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        ) : null}
      </CardContent>
    </Card>
  );
}

function OperatorsCard() {
  const query = useOperators();
  const operators = query.data ?? [];
  const { toast } = useToast();
  const setStatus = useSetOperatorStatus();

  const toggle = async (operator: MarketplaceOperator, active: boolean) => {
    const status = active ? 'active' : 'suspended';
    try {
      await setStatus.mutateAsync({ orgId: operator.organization_id, status });
      toast({ title: active ? 'Operator reinstated' : 'Operator suspended', description: operator.display_name });
    } catch (err) {
      toast({ title: `Could not update ${operator.display_name}`, description: errorText(err), variant: 'destructive' });
    }
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle>Operators</CardTitle>
        <CardDescription>Suspending an operator hides its offers and blocks new orders on them.</CardDescription>
      </CardHeader>
      <CardContent>
        {query.isError ? (
          <Alert variant="destructive">
            <AlertTitle>Operators could not be loaded</AlertTitle>
            <AlertDescription>{errorText(query.error)}</AlertDescription>
          </Alert>
        ) : null}
        {query.isSuccess && operators.length === 0 ? (
          <p className="text-sm text-muted-foreground">No organization has registered as an operator.</p>
        ) : null}
        {operators.length > 0 ? (
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Operator</TableHead>
                  <TableHead>Contact</TableHead>
                  <TableHead>Stripe</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead>Active</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {operators.map((operator) => (
                  <TableRow key={operator.organization_id}>
                    <TableCell>
                      <span className="font-medium">{operator.display_name}</span>
                      <span className="block font-mono text-xs text-muted-foreground">{operator.organization_id}</span>
                    </TableCell>
                    <TableCell className="text-sm">{operator.contact_email || '—'}</TableCell>
                    <TableCell className="font-mono text-xs">{operator.stripe_account_id || 'manual'}</TableCell>
                    <TableCell>
                      <Badge variant={operator.status === 'active' ? 'success' : 'destructive'}>{operator.status}</Badge>
                    </TableCell>
                    <TableCell>
                      <Switch
                        checked={operator.status === 'active'}
                        disabled={setStatus.isPending}
                        aria-label={`${operator.display_name} active`}
                        onCheckedChange={(on) => void toggle(operator, on)}
                      />
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        ) : null}
        <LoadMoreButton
          hasMore={query.hasMore}
          loading={query.isLoadingMore}
          onLoadMore={query.loadMore}
          label="Load more operators"
        />
      </CardContent>
    </Card>
  );
}

function PayoutsCard({ operators }: { operators: MarketplaceOperator[] }) {
  const { toast } = useToast();
  const payouts = usePayouts();
  const generate = useGeneratePayouts();
  const pay = usePayPayout();
  const [paying, setPaying] = useState<Payout | null>(null);
  const [reference, setReference] = useState('');
  const [payError, setPayError] = useState<string | null>(null);

  const stripeAccount = paying
    ? operators.find((o) => o.organization_id === paying.operator_organization_id)?.stripe_account_id ?? ''
    : '';

  const runGenerate = async () => {
    try {
      const created = await generate.mutateAsync();
      toast({
        title: created.length ? `${created.length} payout${created.length === 1 ? '' : 's'} created` : 'Nothing to pay out',
        description: created.length ? undefined : 'No paid marketplace invoice lines are waiting for a payout.',
      });
    } catch (err) {
      toast({ title: 'Could not generate payouts', description: errorText(err), variant: 'destructive' });
    }
  };

  const confirmPay = async () => {
    if (!paying) return;
    if (!stripeAccount && !reference.trim()) {
      setPayError('Enter the reference of the manual payment.');
      return;
    }
    try {
      await pay.mutateAsync({ id: paying.id, reference: stripeAccount ? undefined : reference.trim() });
      toast({ title: 'Payout paid', description: `${formatCents(paying.net_cents)} to ${paying.operator_name}` });
      setPaying(null);
    } catch (err) {
      setPayError(errorText(err));
      // A failed Stripe transfer leaves the payout 'paying': show it.
      void payouts.refetch();
    }
  };

  // Paying a 'paying' payout again resumes its Stripe transfer; the server
  // looks the transfer up before sending anything.
  const retry = async (payout: Payout) => {
    try {
      await pay.mutateAsync({ id: payout.id });
      toast({ title: 'Payout paid', description: `${formatCents(payout.net_cents)} to ${payout.operator_name}` });
    } catch (err) {
      toast({ title: 'Payout not paid', description: errorText(err), variant: 'destructive' });
    }
  };

  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between space-y-0">
        <div>
          <CardTitle>Payouts</CardTitle>
          <CardDescription>Operator earnings from paid invoices, less the platform fee.</CardDescription>
        </div>
        <Button variant="outline" onClick={() => void runGenerate()} disabled={generate.isPending}>
          {generate.isPending ? <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" /> : null}
          Generate payouts
        </Button>
      </CardHeader>
      <CardContent>
        {payouts.isError ? (
          <Alert variant="destructive">
            <AlertTitle>Payouts could not be loaded</AlertTitle>
            <AlertDescription>{errorText(payouts.error)}</AlertDescription>
          </Alert>
        ) : null}
        {payouts.isSuccess && (payouts.data ?? []).length === 0 ? (
          <p className="text-sm text-muted-foreground">No payouts yet.</p>
        ) : null}
        {payouts.data && payouts.data.length > 0 ? (
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Operator</TableHead>
                  <TableHead>Created</TableHead>
                  <TableHead className="text-right">Gross</TableHead>
                  <TableHead className="text-right">Fee</TableHead>
                  <TableHead className="text-right">Net</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead className="text-right">Actions</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {payouts.data.map((payout) => (
                  <TableRow key={payout.id}>
                    <TableCell className="font-medium">{payout.operator_name}</TableCell>
                    <TableCell>{formatDate(payout.created_at)}</TableCell>
                    <TableCell className="text-right font-mono">{formatCents(payout.gross_cents)}</TableCell>
                    <TableCell className="text-right font-mono">{formatCents(payout.fee_cents)}</TableCell>
                    <TableCell className="text-right font-mono">{formatCents(payout.net_cents)}</TableCell>
                    <TableCell>
                      <Badge variant={payout.status === 'paid' ? 'success' : 'outline'}>{payout.status}</Badge>
                      {payout.payment_reference ? (
                        <span className="mt-1 block font-mono text-xs text-muted-foreground">
                          {payout.payment_provider}: {payout.payment_reference}
                        </span>
                      ) : null}
                    </TableCell>
                    <TableCell className="text-right">
                      {payout.status === 'accrued' ? (
                        <Button
                          size="sm"
                          onClick={() => {
                            setReference('');
                            setPayError(null);
                            setPaying(payout);
                          }}
                        >
                          Pay
                        </Button>
                      ) : null}
                      {payout.status === 'paying' ? (
                        <Button size="sm" variant="outline" disabled={pay.isPending} onClick={() => void retry(payout)}>
                          Retry
                        </Button>
                      ) : null}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        ) : null}
        <LoadMoreButton
          hasMore={payouts.hasMore}
          loading={payouts.isLoadingMore}
          onLoadMore={payouts.loadMore}
          label="Load more payouts"
        />
      </CardContent>

      <Dialog open={paying !== null} onOpenChange={(open) => !open && setPaying(null)}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Pay {paying?.operator_name}</DialogTitle>
            <DialogDescription>
              {stripeAccount
                ? `${formatCents(paying?.net_cents)} is sent by Stripe transfer to ${stripeAccount}.`
                : `${formatCents(paying?.net_cents)} must be paid outside NovaCron; record the payment reference.`}
            </DialogDescription>
          </DialogHeader>
          {payError ? (
            <Alert variant="destructive">
              <AlertTitle>Payout not paid</AlertTitle>
              <AlertDescription>{payError}</AlertDescription>
            </Alert>
          ) : null}
          {!stripeAccount ? (
            <div className="space-y-2">
              <Label htmlFor="payout-reference">Payment reference</Label>
              <Input
                id="payout-reference"
                value={reference}
                onChange={(e) => setReference(e.target.value)}
                placeholder="Bank transfer id"
              />
            </div>
          ) : null}
          <DialogFooter>
            <Button variant="outline" onClick={() => setPaying(null)}>
              Close
            </Button>
            <Button onClick={() => void confirmPay()} disabled={pay.isPending}>
              {pay.isPending ? <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" /> : null}
              {stripeAccount ? 'Send transfer' : 'Mark paid'}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </Card>
  );
}

export default function AdminMarketplacePage() {
  const stats = useAdminStats();
  // Node assignment and payout lookups need every operator, not one page.
  const operatorsQuery = useAllOperators();
  const operators = operatorsQuery.data ?? [];
  const orders = stats.data?.orders;

  return (
    <div className="space-y-6 p-4 sm:p-6">
      <div>
        <h1 className="flex items-center gap-2 text-3xl font-bold tracking-tight">
          <Store className="h-7 w-7 text-primary" aria-hidden="true" />
          Marketplace administration
        </h1>
        <p className="text-muted-foreground">Node ownership, operator standing, platform revenue and operator payouts.</p>
      </div>

      {stats.isError ? (
        <Alert variant="destructive">
          <AlertTitle>Marketplace statistics could not be loaded</AlertTitle>
          <AlertDescription>{errorText(stats.error)}</AlertDescription>
        </Alert>
      ) : null}

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          title="Gross volume"
          value={formatCents(stats.data?.gmv_cents)}
          icon={<Banknote className="h-4 w-4 text-muted-foreground" aria-hidden="true" />}
        />
        <StatCard
          title="Platform fees"
          value={formatCents(stats.data?.fee_cents)}
          icon={<Percent className="h-4 w-4 text-muted-foreground" aria-hidden="true" />}
        />
        <StatCard
          title="Operators"
          value={stats.data ? String(stats.data.operators) : '—'}
          icon={<Users className="h-4 w-4 text-muted-foreground" aria-hidden="true" />}
        />
        <StatCard
          title="Active offers"
          value={stats.data ? String(stats.data.active_offers) : '—'}
          icon={<Store className="h-4 w-4 text-muted-foreground" aria-hidden="true" />}
        />
      </div>

      {orders ? (
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2 text-base">
              <ShoppingCart className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
              Orders by status
            </CardTitle>
          </CardHeader>
          <CardContent>
            <dl className="grid grid-cols-2 gap-3 sm:grid-cols-5">
              {ORDER_STATUSES.map((status) => (
                <div key={status} className="rounded-lg border p-3">
                  <dt className="text-xs capitalize text-muted-foreground">{status}</dt>
                  <dd className="text-xl font-semibold">{orders[status] ?? 0}</dd>
                </div>
              ))}
            </dl>
          </CardContent>
        </Card>
      ) : null}

      <NodesCard operators={operators} />
      <OperatorsCard />
      <PayoutsCard operators={operators} />
    </div>
  );
}
