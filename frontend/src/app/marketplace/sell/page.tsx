'use client';

export const dynamic = 'force-dynamic';

import { useState, type FormEvent } from 'react';
import Link from 'next/link';
import { Banknote, Clock, Loader2, Pencil, Plus, Server, ShieldAlert, Store, Wallet } from 'lucide-react';

import AuthGuard from '@/components/auth/AuthGuard';
import { EarningsChart } from '@/components/marketplace/EarningsChart';
import { LoadMoreButton } from '@/components/marketplace/LoadMoreButton';
import { OfferFormDialog } from '@/components/marketplace/OfferFormDialog';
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
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Switch } from '@/components/ui/switch';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { Textarea } from '@/components/ui/textarea';
import { useToast } from '@/components/ui/use-toast';
import {
  useEarnings,
  useMarketplaceNodes,
  useOffers,
  useOperatorProfile,
  usePayouts,
  useRegisterOperator,
  useSetOfferStatus,
  useUpdateOperatorProfile,
} from '@/lib/api/hooks/useMarketplace';
import {
  formatCents,
  formatDate,
  formatPrice,
  type MarketplaceOperator,
  type Offer,
  type OfferStatus,
  type OperatorInput,
} from '@/lib/api/marketplace';
import { isOperatorRole, useRole } from '@/lib/roles';

const MINE = { mine: true } as const;

const OFFER_VARIANT: Record<OfferStatus, BadgeProps['variant']> = {
  draft: 'outline',
  active: 'success',
  paused: 'warning',
  retired: 'secondary',
};

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

type ProfileFormProps = {
  initial?: MarketplaceOperator | null;
  submitLabel: string;
  busy: boolean;
  onSubmit: (body: OperatorInput) => Promise<void>;
};

// ProfileForm registers an operator profile or edits the existing one.
function ProfileForm({ initial, submitLabel, busy, onSubmit }: ProfileFormProps) {
  const [form, setForm] = useState<Required<OperatorInput>>({
    display_name: initial?.display_name ?? '',
    description: initial?.description ?? '',
    contact_email: initial?.contact_email ?? '',
    stripe_account_id: initial?.stripe_account_id ?? '',
  });
  const [error, setError] = useState<string | null>(null);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const name = form.display_name.trim();
    if (name.length < 3 || name.length > 80) {
      setError('Display name must be 3 to 80 characters.');
      return;
    }
    setError(null);
    try {
      await onSubmit({
        display_name: name,
        description: form.description.trim(),
        contact_email: form.contact_email.trim(),
        stripe_account_id: form.stripe_account_id.trim(),
      });
    } catch (err) {
      setError(errorText(err));
    }
  };

  const set = (key: keyof OperatorInput) => (e: { target: { value: string } }) =>
    setForm((prev) => ({ ...prev, [key]: e.target.value }));

  return (
    <form onSubmit={submit} className="space-y-4" noValidate>
      {error ? (
        <Alert variant="destructive">
          <AlertTitle>Profile not saved</AlertTitle>
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      ) : null}
      <div className="space-y-2">
        <Label htmlFor="operator-name">Display name</Label>
        <Input id="operator-name" value={form.display_name} onChange={set('display_name')} maxLength={80} required />
      </div>
      <div className="space-y-2">
        <Label htmlFor="operator-description">Description</Label>
        <Textarea id="operator-description" rows={3} value={form.description} onChange={set('description')} />
      </div>
      <div className="grid gap-4 sm:grid-cols-2">
        <div className="space-y-2">
          <Label htmlFor="operator-email">Contact email</Label>
          <Input id="operator-email" type="email" value={form.contact_email} onChange={set('contact_email')} />
        </div>
        <div className="space-y-2">
          <Label htmlFor="operator-stripe">Stripe account (optional)</Label>
          <Input
            id="operator-stripe"
            value={form.stripe_account_id}
            onChange={set('stripe_account_id')}
            placeholder="acct_…"
            aria-describedby="operator-stripe-help"
          />
          <p id="operator-stripe-help" className="text-xs text-muted-foreground">
            With a connected account, payouts are sent by Stripe transfer; without one an admin pays you manually.
          </p>
        </div>
      </div>
      <Button type="submit" disabled={busy}>
        {busy ? <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" /> : null}
        {submitLabel}
      </Button>
    </form>
  );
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

function OperatorDashboard({ profile }: { profile: MarketplaceOperator }) {
  const { toast } = useToast();
  const earnings = useEarnings();
  const offers = useOffers(MINE);
  const payouts = usePayouts();
  const nodes = useMarketplaceNodes();
  const setStatus = useSetOfferStatus();
  const updateProfile = useUpdateOperatorProfile();
  const [formOpen, setFormOpen] = useState(false);
  const [editing, setEditing] = useState<Offer | null>(null);
  const [retiring, setRetiring] = useState<Offer | null>(null);
  const [profileOpen, setProfileOpen] = useState(false);

  const myNodes = (nodes.data ?? []).filter((n) => n.operator_organization_id === profile.organization_id);
  const myOffers = offers.data ?? [];
  const activeCount = myOffers.filter((o) => o.status === 'active').length;

  const changeStatus = async (offer: Offer, status: OfferStatus) => {
    try {
      await setStatus.mutateAsync({ id: offer.id, status });
      toast({ title: `Offer ${status}`, description: offer.title });
    } catch (err) {
      toast({ title: `Could not set ${offer.title} ${status}`, description: errorText(err), variant: 'destructive' });
    }
  };

  return (
    <>
      <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
        <div>
          <h1 className="flex items-center gap-2 text-3xl font-bold tracking-tight">
            <Store className="h-7 w-7 text-primary" aria-hidden="true" />
            {profile.display_name}
          </h1>
          <p className="text-muted-foreground">Your offers, earnings and payouts as a marketplace operator.</p>
        </div>
        <div className="flex gap-2">
          <Button variant="outline" onClick={() => setProfileOpen(true)}>
            <Pencil className="mr-2 h-4 w-4" aria-hidden="true" />
            Edit profile
          </Button>
          <Button
            onClick={() => {
              setEditing(null);
              setFormOpen(true);
            }}
          >
            <Plus className="mr-2 h-4 w-4" aria-hidden="true" />
            New offer
          </Button>
        </div>
      </div>

      {profile.status === 'suspended' ? (
        <Alert variant="destructive">
          <AlertTitle>Operator suspended</AlertTitle>
          <AlertDescription>
            An admin suspended this operator. Your offers are hidden from buyers and accept no new orders.
          </AlertDescription>
        </Alert>
      ) : null}

      {earnings.isError ? (
        <Alert variant="destructive">
          <AlertTitle>Earnings could not be loaded</AlertTitle>
          <AlertDescription>{errorText(earnings.error)}</AlertDescription>
        </Alert>
      ) : null}

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          title="Pending"
          value={formatCents(earnings.data?.pending_cents)}
          icon={<Clock className="h-4 w-4 text-muted-foreground" aria-hidden="true" />}
        />
        <StatCard
          title="Accrued"
          value={formatCents(earnings.data?.accrued_cents)}
          icon={<Wallet className="h-4 w-4 text-muted-foreground" aria-hidden="true" />}
        />
        <StatCard
          title="Paid out"
          value={formatCents(earnings.data?.paid_cents)}
          icon={<Banknote className="h-4 w-4 text-muted-foreground" aria-hidden="true" />}
        />
        <StatCard
          title="Active offers"
          value={offers.data ? `${activeCount}${offers.hasMore ? '+' : ''}` : '—'}
          icon={<Server className="h-4 w-4 text-muted-foreground" aria-hidden="true" />}
        />
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Earnings</CardTitle>
          <CardDescription>
            Gross is what buyers were invoiced on your offers; net is gross less the platform fee. Last 12 months.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {earnings.data ? <EarningsChart monthly={earnings.data.monthly} /> : null}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>My offers</CardTitle>
          <CardDescription>Switch an offer on to list it; switch it off to pause new orders.</CardDescription>
        </CardHeader>
        <CardContent>
          {offers.isError ? (
            <Alert variant="destructive">
              <AlertTitle>Offers could not be loaded</AlertTitle>
              <AlertDescription>{errorText(offers.error)}</AlertDescription>
            </Alert>
          ) : null}
          {offers.isSuccess && myOffers.length === 0 ? (
            <p className="py-4 text-sm text-muted-foreground">
              No offers yet. {myNodes.length === 0 ? 'An admin must assign a node to you before you can list one.' : ''}
            </p>
          ) : null}
          {myOffers.length > 0 ? (
            <div className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Title</TableHead>
                    <TableHead>Node</TableHead>
                    <TableHead className="text-right">vCPU hour</TableHead>
                    <TableHead>Status</TableHead>
                    <TableHead>Listed</TableHead>
                    <TableHead className="text-right">Actions</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {myOffers.map((offer) => (
                    <TableRow key={offer.id}>
                      <TableCell className="font-medium">
                        <Link href={`/marketplace/offers/${encodeURIComponent(offer.id)}`} className="hover:underline">
                          {offer.title}
                        </Link>
                      </TableCell>
                      <TableCell className="font-mono text-xs">{offer.node_id}</TableCell>
                      <TableCell className="text-right font-mono">{formatPrice(offer.usd_per_vcpu_hour)}</TableCell>
                      <TableCell>
                        <Badge variant={OFFER_VARIANT[offer.status]}>{offer.status}</Badge>
                        {offer.node?.drain_state ? (
                          <p className="mt-1 text-xs text-muted-foreground">Node in maintenance: not listed</p>
                        ) : null}
                      </TableCell>
                      <TableCell>
                        <Switch
                          checked={offer.status === 'active'}
                          disabled={offer.status === 'retired' || setStatus.isPending}
                          aria-label={`List ${offer.title}`}
                          onCheckedChange={(on) => void changeStatus(offer, on ? 'active' : 'paused')}
                        />
                      </TableCell>
                      <TableCell className="text-right">
                        <div className="flex justify-end gap-2">
                          <Button
                            size="sm"
                            variant="outline"
                            disabled={offer.status === 'retired'}
                            onClick={() => {
                              setEditing(offer);
                              setFormOpen(true);
                            }}
                          >
                            Edit
                          </Button>
                          <Button
                            size="sm"
                            variant="destructive"
                            disabled={offer.status === 'retired'}
                            onClick={() => setRetiring(offer)}
                          >
                            Retire
                          </Button>
                        </div>
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          ) : null}
          <LoadMoreButton
            hasMore={offers.hasMore}
            loading={offers.isLoadingMore}
            onLoadMore={offers.loadMore}
            label="Load more offers"
          />
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Payouts</CardTitle>
          <CardDescription>Created by an admin from paid invoices; net is what you receive.</CardDescription>
        </CardHeader>
        <CardContent>
          {payouts.isError ? (
            <Alert variant="destructive">
              <AlertTitle>Payouts could not be loaded</AlertTitle>
              <AlertDescription>{errorText(payouts.error)}</AlertDescription>
            </Alert>
          ) : null}
          {payouts.isSuccess && (payouts.data ?? []).length === 0 ? (
            <p className="py-4 text-sm text-muted-foreground">No payouts yet.</p>
          ) : null}
          {payouts.data && payouts.data.length > 0 ? (
            <div className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Created</TableHead>
                    <TableHead className="text-right">Gross</TableHead>
                    <TableHead className="text-right">Fee</TableHead>
                    <TableHead className="text-right">Net</TableHead>
                    <TableHead>Status</TableHead>
                    <TableHead>Reference</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {payouts.data.map((payout) => (
                    <TableRow key={payout.id}>
                      <TableCell>{formatDate(payout.created_at)}</TableCell>
                      <TableCell className="text-right font-mono">{formatCents(payout.gross_cents)}</TableCell>
                      <TableCell className="text-right font-mono">{formatCents(payout.fee_cents)}</TableCell>
                      <TableCell className="text-right font-mono">{formatCents(payout.net_cents)}</TableCell>
                      <TableCell>
                        <Badge variant={payout.status === 'paid' ? 'success' : 'outline'}>{payout.status}</Badge>
                      </TableCell>
                      <TableCell className="font-mono text-xs">
                        {payout.payment_reference ? `${payout.payment_provider}: ${payout.payment_reference}` : '—'}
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
      </Card>

      <OfferFormDialog open={formOpen} onOpenChange={setFormOpen} offer={editing} nodes={myNodes} />

      <Dialog open={retiring !== null} onOpenChange={(open) => !open && setRetiring(null)}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Retire {retiring?.title}?</DialogTitle>
            <DialogDescription>
              A retired offer is removed from the marketplace for good. Running orders keep running.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setRetiring(null)}>
              Keep offer
            </Button>
            <Button
              variant="destructive"
              onClick={() => {
                if (retiring) void changeStatus(retiring, 'retired');
                setRetiring(null);
              }}
            >
              Retire offer
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <Dialog open={profileOpen} onOpenChange={setProfileOpen}>
        <DialogContent className="sm:max-w-xl">
          <DialogHeader>
            <DialogTitle>Edit operator profile</DialogTitle>
            <DialogDescription>Buyers see your display name and description on every offer.</DialogDescription>
          </DialogHeader>
          <ProfileForm
            initial={profile}
            submitLabel="Save profile"
            busy={updateProfile.isPending}
            onSubmit={async (body) => {
              await updateProfile.mutateAsync(body);
              toast({ title: 'Profile saved' });
              setProfileOpen(false);
            }}
          />
        </DialogContent>
      </Dialog>
    </>
  );
}

// SellNeedsOperatorRole explains why a viewer cannot sell: every operator route
// needs the operator role, so the page asks nothing of the server.
function SellNeedsOperatorRole() {
  return (
    <div className="space-y-6 p-4 sm:p-6">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Sell capacity</h1>
        <p className="text-muted-foreground">
          Operators list fabric nodes in the marketplace and earn from the guests buyers run on them.
        </p>
      </div>
      <Card className="max-w-2xl">
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <ShieldAlert className="h-5 w-5 text-muted-foreground" aria-hidden="true" />
            Selling needs the operator role
          </CardTitle>
          <CardDescription>
            Your account can browse and rent capacity, but registering as an operator and creating offers requires the
            operator role. Ask an administrator of your organization to grant it.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <Button asChild variant="outline">
            <Link href="/marketplace">Browse the marketplace</Link>
          </Button>
        </CardContent>
      </Card>
    </div>
  );
}

function SellBody() {
  // The role is read after mount (the server render cannot see it); until then
  // show a neutral loading line and ask the server nothing.
  const canSell = useRole(isOperatorRole);
  if (canSell === undefined) {
    return (
      <div className="flex items-center p-4 text-sm text-muted-foreground sm:p-6" role="status">
        <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" />
        Loading…
      </div>
    );
  }
  return canSell ? <OperatorSellBody /> : <SellNeedsOperatorRole />;
}

function OperatorSellBody() {
  const { toast } = useToast();
  const profile = useOperatorProfile();
  const register = useRegisterOperator();

  return (
    <div className="space-y-6 p-4 sm:p-6">
      {profile.isPending ? (
        <div className="flex items-center text-sm text-muted-foreground">
          <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" />
          Loading operator profile…
        </div>
      ) : null}
      {profile.isError ? (
        <Alert variant="destructive">
          <AlertTitle>Operator profile could not be loaded</AlertTitle>
          <AlertDescription>{errorText(profile.error)}</AlertDescription>
        </Alert>
      ) : null}
      {profile.isSuccess && profile.data === null ? (
        <>
          <div>
            <h1 className="text-3xl font-bold tracking-tight">Sell capacity</h1>
            <p className="text-muted-foreground">
              Register your organization as an operator to list fabric nodes in the marketplace and earn from them.
            </p>
          </div>
          <Card className="max-w-2xl">
            <CardHeader>
              <CardTitle>Become an operator</CardTitle>
              <CardDescription>
                After you register, an admin assigns your nodes; then you can create offers on them. The platform keeps
                a fee on every order.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <ProfileForm
                submitLabel="Register as operator"
                busy={register.isPending}
                onSubmit={async (body) => {
                  await register.mutateAsync(body);
                  toast({ title: 'Registered as operator', description: body.display_name });
                }}
              />
            </CardContent>
          </Card>
        </>
      ) : null}
      {profile.data ? <OperatorDashboard profile={profile.data} /> : null}
    </div>
  );
}

export default function MarketplaceSellPage() {
  return (
    <AuthGuard>
      <SellBody />
    </AuthGuard>
  );
}
