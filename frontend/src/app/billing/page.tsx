'use client';

export const dynamic = 'force-dynamic';

import { useCallback, useEffect, useState } from 'react';
import { useSearchParams } from 'next/navigation';
import {
  Activity,
  ArrowLeftRight,
  ChevronDown,
  ChevronUp,
  DollarSign,
  Gauge,
  HardDrive,
  Loader2,
  Receipt,
  RefreshCw,
  ServerCog,
} from 'lucide-react';

import AuthGuard from '@/components/auth/AuthGuard';
import { LoadMoreButton } from '@/components/marketplace/LoadMoreButton';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { useToast } from '@/components/ui/use-toast';
import { buildApiUrl } from '@/lib/api/origin';
import { authService } from '@/lib/auth';
import {
  BillingApiError,
  billingApi,
  type Invoice,
  type InvoiceLine,
  type PeerCollectResult,
  type UsageEvent,
} from '@/lib/api/billing';
import { isAdminRole, useRole } from '@/lib/roles';

const USAGE_SUMMARY_PATH = '/api/billing/usage/summary';

// formatCents renders an integer-cents money value as USD.
function formatCents(cents: number | null | undefined): string {
  if (typeof cents !== 'number' || !Number.isFinite(cents)) {
    return '—';
  }
  return (cents / 100).toLocaleString('en-US', { style: 'currency', currency: 'USD' });
}

// Mirrors usageTotals in backend/cmd/api-server/billing_usage.go.
type BillingUsageTotals = {
  egress_bytes: number;
  egress_gb: number;
  migrations: number;
  job_seconds: number;
  vcpu_seconds: number;
  vcpu_hours: number;
  estimated_cost_usd: number;
};

// Mirrors usageRates in backend/cmd/api-server/billing_usage.go; every rate is
// USD per unit and defaults to 0 (unpriced, not free).
type BillingRateCard = {
  usd_per_gb_egress: number;
  usd_per_vcpu_hour: number;
  usd_per_job_second: number;
  usd_per_migration: number;
};

type BillingUsageSummary = {
  org_id: string | null;
  from: string;
  to: string;
  totals: BillingUsageTotals;
  rate_card: BillingRateCard;
  note?: string;
};

const RATE_CARD_ROWS: { key: keyof BillingRateCard; label: string; unit: string; env: string }[] = [
  { key: 'usd_per_gb_egress', label: 'Egress', unit: 'per GB', env: 'NOVACRON_RATE_PER_GB_EGRESS' },
  { key: 'usd_per_vcpu_hour', label: 'vCPU', unit: 'per vCPU hour', env: 'NOVACRON_RATE_PER_VCPU_HOUR' },
  { key: 'usd_per_job_second', label: 'Job seconds', unit: 'per job second', env: 'NOVACRON_RATE_PER_JOB_SECOND' },
  { key: 'usd_per_migration', label: 'Migrations', unit: 'per migration', env: 'NOVACRON_RATE_PER_MIGRATION' },
];

const BYTE_UNITS = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];

function formatBytes(value: number | null | undefined): string {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    return '—';
  }

  let scaled = value;
  let unit = 0;
  while (scaled >= 1024 && unit < BYTE_UNITS.length - 1) {
    scaled /= 1024;
    unit += 1;
  }

  return `${unit === 0 ? scaled : scaled.toFixed(1)} ${BYTE_UNITS[unit]}`;
}

function formatNumber(value: number | null | undefined, digits = 0): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return '—';
  }

  return value.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

// Rates and unit prices carry up to 8 decimals (invoice_lines.unit_price_usd is
// NUMERIC(18,8)); rounding them harder would show a priced meter as free.
function formatUsd(value: number | null | undefined, maximumFractionDigits = 8): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return '—';
  }

  return value.toLocaleString('en-US', {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits: 2,
    maximumFractionDigits,
  });
}

// paymentReturnNotice words the alert shown after a Stripe redirect: only a
// `paid` invoice is reported as paid.
function paymentReturnNotice(invoice: Invoice | null, error: string | null): { title: string; description: string } {
  if (error) {
    return {
      title: 'Payment processing',
      description: `The invoice status could not be read: ${error}. Reload this page to check again.`,
    };
  }
  if (!invoice) {
    return { title: 'Payment processing', description: 'Checking the invoice status…' };
  }
  if (invoice.status === 'paid') {
    return { title: 'Payment confirmed', description: `Invoice ${invoice.number} is marked paid.` };
  }
  if (invoice.status === 'void') {
    return {
      title: 'Invoice voided',
      description: `Invoice ${invoice.number} was voided and is not marked paid. If you were charged, contact your administrator.`,
    };
  }
  return {
    title: 'Payment processing',
    description: `The payment for ${invoice.number} is not confirmed yet. Reload this page to check again.`,
  };
}

function usageTotal(summary: BillingUsageSummary | null): number {
  if (!summary) {
    return 0;
  }

  const { totals } = summary;
  return [totals.egress_bytes, totals.migrations, totals.job_seconds, totals.vcpu_seconds].reduce<number>(
    (sum, value) => sum + (typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : 0),
    0,
  );
}

// formatEventTimestamp renders a usage event's occurrence time in UTC,
// seconds precision, without depending on the browser's locale or timezone.
function formatEventTimestamp(value: string | null | undefined): string {
  if (!value) {
    return '—';
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return date.toISOString().slice(0, 19).replace('T', ' ');
}

// isNotOpenConflict reports the 409 an invoice action answers when another
// request already moved the invoice out of `open`.
function isNotOpenConflict(error: unknown): boolean {
  return error instanceof BillingApiError && error.status === 409;
}

function isUnpriced(card: BillingRateCard | null | undefined): boolean {
  if (!card) {
    return true;
  }

  return RATE_CARD_ROWS.every((row) => {
    const rate = card[row.key];
    return !(typeof rate === 'number' && Number.isFinite(rate) && rate > 0);
  });
}

// The billing route answers failures with `{"error": "..."}` (401/500), so
// surface that message instead of the raw status when the body carries one.
async function describeFailure(response: Response): Promise<string> {
  const body = await response.text();

  if (body) {
    try {
      const parsed = JSON.parse(body) as { error?: unknown; message?: unknown };
      if (typeof parsed.error === 'string' && parsed.error) {
        return parsed.error;
      }
      if (typeof parsed.message === 'string' && parsed.message) {
        return parsed.message;
      }
    } catch {
      // Non-JSON bodies fall through to the raw text.
    }

    return body;
  }

  return `Billing usage request failed (HTTP ${response.status})`;
}

async function fetchUsageSummary(): Promise<BillingUsageSummary> {
  const token = authService.getToken();
  const response = await fetch(buildApiUrl(USAGE_SUMMARY_PATH), {
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
  });

  if (!response.ok) {
    throw new Error(await describeFailure(response));
  }

  return (await response.json()) as BillingUsageSummary;
}

function MetricCard({
  title,
  value,
  description,
  icon,
}: {
  title: string;
  value: string;
  description: string;
  icon: React.ReactNode;
}) {
  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
        <CardTitle className="text-sm font-medium">{title}</CardTitle>
        {icon}
      </CardHeader>
      <CardContent className="space-y-2">
        <div className="text-2xl font-semibold">{value}</div>
        <p className="text-xs text-muted-foreground">{description}</p>
      </CardContent>
    </Card>
  );
}

export default function BillingPage() {
  const [summary, setSummary] = useState<BillingUsageSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);

  const searchParams = useSearchParams();
  // Hidden until mounted: the role is read after the server render.
  const isAdmin = useRole(isAdminRole) === true;
  const [invoices, setInvoices] = useState<Invoice[]>([]);
  const [invoicesLoading, setInvoicesLoading] = useState(true);
  const [invoicesError, setInvoicesError] = useState<string | null>(null);
  const [invoicesHasMore, setInvoicesHasMore] = useState(false);
  const [loadingMoreInvoices, setLoadingMoreInvoices] = useState(false);
  const [payError, setPayError] = useState<string | null>(null);
  const [generating, setGenerating] = useState(false);
  const [detail, setDetail] = useState<Invoice | null>(null);
  // Stripe redirects back to ?invoice=<id>&paid=1. The query is only a claim,
  // so the notice reports what the invoice itself says.
  const returnedInvoiceId = searchParams.get('paid') === '1' ? searchParams.get('invoice') : null;
  const [returnedInvoice, setReturnedInvoice] = useState<Invoice | null>(null);
  const [returnedInvoiceError, setReturnedInvoiceError] = useState<string | null>(null);

  // Raw usage events are read lazily the first time the section is opened;
  // the list is paged like invoices.
  const [usageOpen, setUsageOpen] = useState(false);
  const [usageLoaded, setUsageLoaded] = useState(false);
  const [usageEvents, setUsageEvents] = useState<UsageEvent[]>([]);
  const [usageLoading, setUsageLoading] = useState(false);
  const [usageError, setUsageError] = useState<string | null>(null);
  const [usageHasMore, setUsageHasMore] = useState(false);
  const [loadingMoreUsage, setLoadingMoreUsage] = useState(false);

  // Admin invoice actions: mark-paid needs a reference, void needs a confirm.
  const [markPaidTarget, setMarkPaidTarget] = useState<Invoice | null>(null);
  const [markPaidReference, setMarkPaidReference] = useState('');
  const [markPaidError, setMarkPaidError] = useState<string | null>(null);
  const [markPaidPending, setMarkPaidPending] = useState(false);
  const [voidTarget, setVoidTarget] = useState<Invoice | null>(null);
  const [voidError, setVoidError] = useState<string | null>(null);
  const [voidPending, setVoidPending] = useState(false);

  // Peer collection result: one row per peer, errors and refusals included.
  const [collecting, setCollecting] = useState(false);
  const [collectResult, setCollectResult] = useState<Record<string, PeerCollectResult> | null>(null);
  const [collectError, setCollectError] = useState<string | null>(null);

  const { toast } = useToast();

  // GET /api/billing/invoices is paged: the first page loads here and
  // "Load more invoices" appends the next one while the server has more.
  const loadInvoices = useCallback(async () => {
    try {
      const page = await billingApi.listInvoices();
      setInvoices(page.items);
      setInvoicesHasMore(page.hasMore && page.items.length > 0);
      setInvoicesError(null);
    } catch (loadError) {
      setInvoices([]);
      setInvoicesHasMore(false);
      setInvoicesError(
        `Failed to load invoices: ${loadError instanceof Error ? loadError.message : 'unknown error'}`,
      );
    } finally {
      setInvoicesLoading(false);
    }
  }, []);

  const loadMoreInvoices = async () => {
    setLoadingMoreInvoices(true);
    try {
      const page = await billingApi.listInvoices({ offset: invoices.length });
      setInvoices((prev) => [...prev, ...page.items]);
      setInvoicesHasMore(page.hasMore && page.items.length > 0);
      setInvoicesError(null);
    } catch (loadError) {
      setInvoicesError(
        `Failed to load more invoices: ${loadError instanceof Error ? loadError.message : 'unknown error'}`,
      );
    } finally {
      setLoadingMoreInvoices(false);
    }
  };

  const loadSummary = useCallback(async () => {
    try {
      setSummary(await fetchUsageSummary());
      setError(null);
    } catch (loadError) {
      setSummary(null);
      setError(
        `Failed to load billing usage: ${loadError instanceof Error ? loadError.message : 'unknown error'}`,
      );
    }
  }, []);

  useEffect(() => {
    let cancelled = false;

    const loadInitialSummary = async () => {
      await loadSummary();
      if (!cancelled) {
        setLoading(false);
      }
    };

    void loadInitialSummary();

    return () => {
      cancelled = true;
    };
  }, [loadSummary]);

  useEffect(() => {
    void loadInvoices();
  }, [loadInvoices]);

  useEffect(() => {
    if (!returnedInvoiceId) {
      return undefined;
    }
    let cancelled = false;
    void billingApi.getInvoice(returnedInvoiceId).then(
      (invoice) => {
        if (!cancelled) {
          setReturnedInvoice(invoice);
        }
      },
      (lookupError) => {
        if (!cancelled) {
          setReturnedInvoiceError(lookupError instanceof Error ? lookupError.message : 'unknown error');
        }
      },
    );
    return () => {
      cancelled = true;
    };
  }, [returnedInvoiceId]);

  const refreshSummary = async () => {
    setRefreshing(true);
    try {
      await loadSummary();
    } finally {
      setRefreshing(false);
    }
  };

  const handlePay = async (invoice: Invoice) => {
    setPayError(null);
    try {
      const { payment_url } = await billingApi.payInvoice(invoice.id);
      window.location.href = payment_url;
    } catch (payErr) {
      setPayError(payErr instanceof Error ? payErr.message : 'payment failed');
    }
  };

  const handleGenerate = async () => {
    setGenerating(true);
    setPayError(null);
    try {
      await billingApi.generateInvoices({});
      await loadInvoices();
    } catch (genErr) {
      setPayError(genErr instanceof Error ? genErr.message : 'generation failed');
    } finally {
      setGenerating(false);
    }
  };

  const openDetail = async (invoice: Invoice) => {
    try {
      setDetail(await billingApi.getInvoice(invoice.id));
    } catch {
      setDetail(invoice);
    }
  };

  const loadUsageEvents = useCallback(async () => {
    setUsageLoading(true);
    try {
      const page = await billingApi.listUsageEvents();
      setUsageEvents(page.items);
      setUsageHasMore(page.hasMore && page.items.length > 0);
      setUsageError(null);
    } catch (loadError) {
      setUsageEvents([]);
      setUsageHasMore(false);
      setUsageError(
        `Failed to load usage events: ${loadError instanceof Error ? loadError.message : 'unknown error'}`,
      );
    } finally {
      setUsageLoading(false);
    }
  }, []);

  const loadMoreUsage = async () => {
    setLoadingMoreUsage(true);
    try {
      const page = await billingApi.listUsageEvents({ offset: usageEvents.length });
      setUsageEvents((prev) => [...prev, ...page.items]);
      setUsageHasMore(page.hasMore && page.items.length > 0);
      setUsageError(null);
    } catch (loadError) {
      setUsageError(
        `Failed to load more usage events: ${loadError instanceof Error ? loadError.message : 'unknown error'}`,
      );
    } finally {
      setLoadingMoreUsage(false);
    }
  };

  const toggleUsage = () => {
    const next = !usageOpen;
    setUsageOpen(next);
    if (next && !usageLoaded) {
      setUsageLoaded(true);
      void loadUsageEvents();
    }
  };

  const handleCollect = async () => {
    setCollecting(true);
    setCollectError(null);
    // The per-peer outcome belongs in view, so open the section it lives in.
    setUsageOpen(true);
    if (!usageLoaded) {
      setUsageLoaded(true);
      void loadUsageEvents();
    }
    try {
      const result = await billingApi.collectUsage();
      setCollectResult(result);
      const peerCount = Object.keys(result).length;
      toast({
        title: 'Peer usage collected',
        description:
          peerCount === 0
            ? 'This node has no migration peers to collect from.'
            : `${peerCount} peer${peerCount === 1 ? '' : 's'} answered; see the per-peer result.`,
      });
      if (usageLoaded) {
        await loadUsageEvents();
      }
    } catch (collectErr) {
      setCollectResult(null);
      setCollectError(
        `Collection failed: ${collectErr instanceof Error ? collectErr.message : 'unknown error'}`,
      );
    } finally {
      setCollecting(false);
    }
  };

  const openMarkPaid = (invoice: Invoice) => {
    setMarkPaidReference('');
    setMarkPaidError(null);
    setMarkPaidTarget(invoice);
  };

  const handleMarkPaid = async () => {
    if (!markPaidTarget) {
      return;
    }
    const reference = markPaidReference.trim();
    if (!reference) {
      setMarkPaidError('Enter the payment reference the operator recorded.');
      return;
    }
    setMarkPaidPending(true);
    setMarkPaidError(null);
    try {
      await billingApi.markPaid(markPaidTarget.id, reference);
      toast({ title: 'Invoice marked paid', description: markPaidTarget.number });
      setMarkPaidTarget(null);
      setMarkPaidReference('');
      await loadInvoices();
    } catch (markErr) {
      const message = markErr instanceof Error ? markErr.message : 'mark paid failed';
      setMarkPaidError(message);
      if (isNotOpenConflict(markErr)) {
        await loadInvoices();
        toast({ title: 'Invoice is no longer open', description: 'The invoice list has been refreshed.' });
      }
    } finally {
      setMarkPaidPending(false);
    }
  };

  const openVoid = (invoice: Invoice) => {
    setVoidError(null);
    setVoidTarget(invoice);
  };

  const handleVoid = async () => {
    if (!voidTarget) {
      return;
    }
    setVoidPending(true);
    setVoidError(null);
    try {
      await billingApi.voidInvoice(voidTarget.id);
      toast({ title: 'Invoice voided', description: voidTarget.number });
      setVoidTarget(null);
      await loadInvoices();
    } catch (voidErr) {
      const message = voidErr instanceof Error ? voidErr.message : 'void failed';
      setVoidError(message);
      if (isNotOpenConflict(voidErr)) {
        await loadInvoices();
        toast({ title: 'Invoice is no longer open', description: 'The invoice list has been refreshed.' });
      }
    } finally {
      setVoidPending(false);
    }
  };

  const totals = summary?.totals ?? null;
  const hasActivity = usageTotal(summary) > 0;
  const unpriced = isUnpriced(summary?.rate_card);
  const returnNotice = returnedInvoiceId ? paymentReturnNotice(returnedInvoice, returnedInvoiceError) : null;

  return (
    <AuthGuard>
      <div className="container mx-auto space-y-6 p-6">
        <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          <div>
            <h1 className="text-3xl font-bold tracking-tight">Billing</h1>
            <p className="text-muted-foreground">
              Measured consumption for the trailing window from GET /api/billing/usage/summary — egress, migrations, job
              seconds and vCPU hours with the operator rate card applied.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <Button variant="outline" onClick={refreshSummary} disabled={refreshing || loading}>
              {refreshing ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : <RefreshCw className="mr-2 h-4 w-4" />}
              Refresh
            </Button>
          </div>
        </div>

        {error ? (
          <Alert variant="destructive">
            <AlertTitle>Billing usage load failed</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        ) : null}

        {loading ? (
          <Card>
            <CardContent className="flex items-center pt-6 text-sm text-muted-foreground">
              <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              Loading metered usage…
            </CardContent>
          </Card>
        ) : null}

        {summary && !hasActivity ? (
          <Alert>
            <Receipt className="h-4 w-4" />
            <AlertTitle>No metered activity yet; rates are operator-configured</AlertTitle>
            <AlertDescription>
              The summary endpoint returned zero measured egress, migrations, job seconds and vCPU seconds for this
              window. Rates are set by the operator from NOVACRON_RATE_* environment variables; a zero rate means
              unpriced, not free.
            </AlertDescription>
          </Alert>
        ) : null}

        {summary ? (
          <>
            <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-5">
              <MetricCard
                title="Total egress"
                value={formatBytes(totals?.egress_bytes)}
                description={`${formatNumber(totals?.egress_gb, 3)} GiB billed from measured transfer bytes.`}
                icon={<ArrowLeftRight className="h-4 w-4 text-muted-foreground" />}
              />
              <MetricCard
                title="Migrations"
                value={formatNumber(totals?.migrations)}
                description="Completed migrations recorded as `migration` usage events."
                icon={<HardDrive className="h-4 w-4 text-muted-foreground" />}
              />
              <MetricCard
                title="Job seconds"
                value={formatNumber(totals?.job_seconds, 1)}
                description="Fabric job wall-clock seconds observed at terminal transition."
                icon={<Activity className="h-4 w-4 text-muted-foreground" />}
              />
              <MetricCard
                title="vCPU hours"
                value={formatNumber(totals?.vcpu_hours, 2)}
                description={`${formatNumber(totals?.vcpu_seconds, 0)} vCPU seconds metered as \`vcpu_seconds\` usage events for running KVM guests.`}
                icon={<Gauge className="h-4 w-4 text-muted-foreground" />}
              />
              <MetricCard
                title="Estimated cost (USD)"
                value={formatUsd(totals?.estimated_cost_usd, 4)}
                description={
                  unpriced
                    ? 'Computed with the configured rate card; every rate is 0, so this total is unpriced.'
                    : 'Computed with the configured rate card below.'
                }
                icon={<DollarSign className="h-4 w-4 text-muted-foreground" />}
              />
            </div>

            {/* grid-cols-1 (minmax(0, 1fr)) lets the cards shrink to a phone's
                width; the rate card's table then scrolls inside its card. */}
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <Card>
                <CardHeader>
                  <CardTitle>Window</CardTitle>
                  <CardDescription>
                    Inclusive start and exclusive end of the window the summary aggregated, as returned by the endpoint.
                  </CardDescription>
                </CardHeader>
                <CardContent className="space-y-3">
                  <div className="flex items-center justify-between gap-4 rounded-lg border p-4">
                    <div className="text-sm text-muted-foreground">From</div>
                    <div className="min-w-0 break-all text-right font-mono text-sm">{summary.from}</div>
                  </div>
                  <div className="flex items-center justify-between gap-4 rounded-lg border p-4">
                    <div className="text-sm text-muted-foreground">To</div>
                    <div className="min-w-0 break-all text-right font-mono text-sm">{summary.to}</div>
                  </div>
                  <div className="flex items-center justify-between gap-4 rounded-lg border p-4">
                    <div className="text-sm text-muted-foreground">Scope</div>
                    <div className="min-w-0 break-all text-right font-mono text-sm">{summary.org_id ?? 'all organizations (admin scope)'}</div>
                  </div>
                  {summary.note ? <p className="text-xs text-muted-foreground">{summary.note}</p> : null}
                </CardContent>
              </Card>

              <Card>
                <CardHeader>
                  <CardTitle className="flex items-center gap-2">
                    <Receipt className="h-4 w-4 text-muted-foreground" />
                    Rate card
                  </CardTitle>
                  <CardDescription>
                    Operator-configured USD rates applied to the measured totals. Zero means unpriced, not free.
                    {unpriced ? ' Every rate is currently 0.' : ''}
                  </CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Meter</TableHead>
                        <TableHead>Unit</TableHead>
                        <TableHead className="text-right">Rate (USD)</TableHead>
                        <TableHead>Environment</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {RATE_CARD_ROWS.map((row) => (
                        <TableRow key={row.key}>
                          <TableCell className="font-medium">{row.label}</TableCell>
                          <TableCell>{row.unit}</TableCell>
                          <TableCell className="text-right font-mono">
                            {formatUsd(summary.rate_card[row.key])}
                          </TableCell>
                          <TableCell className="font-mono text-xs text-muted-foreground">{row.env}</TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </CardContent>
              </Card>
            </div>
          </>
        ) : null}

        {returnNotice ? (
          <Alert>
            <Receipt className="h-4 w-4" />
            <AlertTitle>{returnNotice.title}</AlertTitle>
            <AlertDescription>{returnNotice.description}</AlertDescription>
          </Alert>
        ) : null}

        <Card>
          <CardHeader className="flex flex-row items-center justify-between space-y-0">
            <div>
              <CardTitle className="flex items-center gap-2">
                <Receipt className="h-4 w-4 text-muted-foreground" />
                Invoices
              </CardTitle>
              <CardDescription>Numbered, priced documents for measured usage.</CardDescription>
            </div>
            {isAdmin ? (
              <Button variant="outline" onClick={handleGenerate} disabled={generating}>
                {generating ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : <Receipt className="mr-2 h-4 w-4" />}
                Generate last month
              </Button>
            ) : null}
          </CardHeader>
          <CardContent>
            {payError ? (
              <Alert variant="destructive" className="mb-4">
                <AlertTitle>Payment</AlertTitle>
                <AlertDescription>{payError}</AlertDescription>
              </Alert>
            ) : null}
            {invoicesError ? (
              <Alert variant="destructive" className="mb-4">
                <AlertTitle>Invoices load failed</AlertTitle>
                <AlertDescription>{invoicesError}</AlertDescription>
              </Alert>
            ) : null}
            {invoicesLoading ? (
              <div className="flex items-center py-4 text-sm text-muted-foreground">
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                Loading invoices…
              </div>
            ) : invoices.length === 0 ? (
              <p className="py-4 text-sm text-muted-foreground">No invoices yet.</p>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Number</TableHead>
                    <TableHead>Period</TableHead>
                    <TableHead className="text-right">Total</TableHead>
                    <TableHead>Status</TableHead>
                    <TableHead className="text-right">Actions</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {invoices.map((invoice) => (
                    <TableRow key={invoice.id}>
                      <TableCell className="font-mono text-sm">{invoice.number}</TableCell>
                      <TableCell className="text-sm">
                        {invoice.period_start.slice(0, 10)} → {invoice.period_end.slice(0, 10)}
                      </TableCell>
                      <TableCell className="text-right font-mono text-sm">
                        {formatCents(invoice.total_cents)}
                      </TableCell>
                      <TableCell>
                        <Badge variant={invoice.status === 'paid' ? 'success' : invoice.status === 'void' ? 'secondary' : 'outline'}>
                          {invoice.status}
                        </Badge>
                      </TableCell>
                      <TableCell className="text-right">
                        <div className="flex justify-end gap-2">
                          <Button variant="outline" size="sm" onClick={() => openDetail(invoice)}>
                            View
                          </Button>
                          {invoice.status === 'open' ? (
                            <Button size="sm" onClick={() => handlePay(invoice)}>
                              Pay
                            </Button>
                          ) : null}
                          {isAdmin && invoice.status === 'open' ? (
                            <>
                              <Button variant="outline" size="sm" onClick={() => openMarkPaid(invoice)}>
                                Mark paid
                              </Button>
                              <Button variant="outline" size="sm" onClick={() => openVoid(invoice)}>
                                Void
                              </Button>
                            </>
                          ) : null}
                        </div>
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
            {!invoicesLoading ? (
              <LoadMoreButton
                hasMore={invoicesHasMore}
                loading={loadingMoreInvoices}
                onLoadMore={loadMoreInvoices}
                label="Load more invoices"
              />
            ) : null}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex flex-row items-center justify-between space-y-0">
            <div>
              <CardTitle className="flex items-center gap-2">
                <Activity className="h-4 w-4 text-muted-foreground" />
                Raw usage events
              </CardTitle>
              <CardDescription>
                The individual measured events behind the totals above, newest first. Paged like invoices.
              </CardDescription>
            </div>
            <div className="flex items-center gap-2">
              {isAdmin ? (
                <Button variant="outline" onClick={handleCollect} disabled={collecting}>
                  {collecting ? (
                    <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                  ) : (
                    <ServerCog className="mr-2 h-4 w-4" />
                  )}
                  Collect peer usage
                </Button>
              ) : null}
              <Button variant="ghost" onClick={toggleUsage} aria-expanded={usageOpen} aria-controls="raw-usage-events">
                {usageOpen ? (
                  <ChevronUp className="mr-2 h-4 w-4" aria-hidden="true" />
                ) : (
                  <ChevronDown className="mr-2 h-4 w-4" aria-hidden="true" />
                )}
                {usageOpen ? 'Hide events' : 'Show events'}
              </Button>
            </div>
          </CardHeader>
          {usageOpen ? (
            <CardContent id="raw-usage-events" className="space-y-4">
              {collectError ? (
                <Alert variant="destructive">
                  <AlertTitle>Usage collection failed</AlertTitle>
                  <AlertDescription>{collectError}</AlertDescription>
                </Alert>
              ) : null}
              {collectResult ? (
                Object.keys(collectResult).length === 0 ? (
                  <p className="text-sm text-muted-foreground">
                    No peers answered. This node has no migration peers configured.
                  </p>
                ) : (
                  <div className="overflow-x-auto">
                    <Table>
                      <TableHeader>
                        <TableRow>
                          <TableHead>Peer</TableHead>
                          <TableHead className="text-right">Imported</TableHead>
                          <TableHead className="text-right">Skipped</TableHead>
                          <TableHead>Rejected</TableHead>
                          <TableHead>Error</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {Object.entries(collectResult).map(([peer, result]) => (
                          <TableRow key={peer}>
                            <TableCell className="font-mono text-sm">{peer}</TableCell>
                            <TableCell className="text-right font-mono text-sm">{result.imported}</TableCell>
                            <TableCell className="text-right font-mono text-sm">{result.skipped ?? 0}</TableCell>
                            <TableCell className="max-w-xs text-xs">
                              {result.rejected && result.rejected.length > 0 ? result.rejected.join('; ') : '—'}
                            </TableCell>
                            <TableCell className={result.error ? 'text-xs text-destructive' : 'text-xs'}>
                              {result.error || '—'}
                            </TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </div>
                )
              ) : null}
              {usageError ? (
                <Alert variant="destructive">
                  <AlertTitle>Usage events load failed</AlertTitle>
                  <AlertDescription>{usageError}</AlertDescription>
                </Alert>
              ) : null}
              {usageLoading ? (
                <div className="flex items-center py-4 text-sm text-muted-foreground">
                  <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                  Loading usage events…
                </div>
              ) : usageEvents.length === 0 ? (
                <p className="py-4 text-sm text-muted-foreground">No usage events in this window.</p>
              ) : (
                <div className="overflow-x-auto">
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Type</TableHead>
                        <TableHead className="text-right">Quantity</TableHead>
                        <TableHead>Unit</TableHead>
                        <TableHead>VM / job</TableHead>
                        <TableHead>Occurred at (UTC)</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {usageEvents.map((event, index) => (
                        <TableRow key={`${event.event_type}-${event.occurred_at}-${index}`}>
                          <TableCell className="font-medium">{event.event_type}</TableCell>
                          <TableCell className="text-right font-mono text-sm">
                            {formatNumber(event.quantity, 2)}
                          </TableCell>
                          <TableCell className="font-mono text-xs">{event.unit}</TableCell>
                          <TableCell className="font-mono text-xs">{event.vm_id || event.job_id || '—'}</TableCell>
                          <TableCell className="whitespace-nowrap font-mono text-xs">
                            {formatEventTimestamp(event.occurred_at)}
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
              )}
              <LoadMoreButton
                hasMore={usageHasMore}
                loading={loadingMoreUsage}
                onLoadMore={loadMoreUsage}
                label="Load more usage events"
              />
            </CardContent>
          ) : null}
        </Card>

        <Dialog open={markPaidTarget !== null} onOpenChange={(open) => !open && setMarkPaidTarget(null)}>
          <DialogContent>
            <DialogHeader>
              <DialogTitle>Mark invoice paid</DialogTitle>
              <DialogDescription>
                {markPaidTarget
                  ? `${markPaidTarget.number} · ${formatCents(markPaidTarget.total_cents)}. Record the reference the payment arrived with.`
                  : ''}
              </DialogDescription>
            </DialogHeader>
            <div className="space-y-3">
              {markPaidError ? (
                <Alert variant="destructive">
                  <AlertTitle>Invoice not marked paid</AlertTitle>
                  <AlertDescription>{markPaidError}</AlertDescription>
                </Alert>
              ) : null}
              <div className="space-y-2">
                <Label htmlFor="mark-paid-reference">Payment reference</Label>
                <Input
                  id="mark-paid-reference"
                  value={markPaidReference}
                  onChange={(e) => setMarkPaidReference(e.target.value)}
                  placeholder="bank transfer id, receipt number…"
                  autoComplete="off"
                />
              </div>
            </div>
            <div className="flex justify-end gap-2">
              <Button variant="outline" onClick={() => setMarkPaidTarget(null)}>
                Cancel
              </Button>
              <Button disabled={markPaidPending} onClick={() => void handleMarkPaid()}>
                {markPaidPending ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : null}
                Confirm payment
              </Button>
            </div>
          </DialogContent>
        </Dialog>

        <Dialog open={voidTarget !== null} onOpenChange={(open) => !open && setVoidTarget(null)}>
          <DialogContent>
            <DialogHeader>
              <DialogTitle>Void {voidTarget?.number}?</DialogTitle>
              <DialogDescription>
                A void invoice is never payable and keeps its number. Usage it covered is not re-billed by this action.
              </DialogDescription>
            </DialogHeader>
            {voidError ? (
              <Alert variant="destructive">
                <AlertTitle>Invoice not voided</AlertTitle>
                <AlertDescription>{voidError}</AlertDescription>
              </Alert>
            ) : null}
            <div className="flex justify-end gap-2">
              <Button variant="outline" onClick={() => setVoidTarget(null)}>
                Keep invoice
              </Button>
              <Button variant="destructive" disabled={voidPending} onClick={() => void handleVoid()}>
                {voidPending ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : null}
                Void invoice
              </Button>
            </div>
          </DialogContent>
        </Dialog>

        <Dialog open={detail !== null} onOpenChange={(open) => !open && setDetail(null)}>
          <DialogContent>
            <DialogHeader>
              <DialogTitle>{detail?.number}</DialogTitle>
              <DialogDescription>
                {detail ? `${formatCents(detail.total_cents)} · ${detail.status}` : ''}
              </DialogDescription>
            </DialogHeader>
            {detail?.lines && detail.lines.length > 0 ? (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Description</TableHead>
                    <TableHead className="text-right">Quantity</TableHead>
                    <TableHead className="text-right">Unit price</TableHead>
                    <TableHead className="text-right">Amount</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {detail.lines.map((line: InvoiceLine, i: number) => (
                    <TableRow key={`${line.kind}-${i}`}>
                      <TableCell className="text-sm">{line.description}</TableCell>
                      <TableCell className="text-right font-mono text-sm">
                        {line.quantity.toLocaleString('en-US', { maximumFractionDigits: 6 })} {line.unit}
                      </TableCell>
                      <TableCell className="text-right font-mono text-sm">
                        {formatUsd(line.unit_price_usd)}
                      </TableCell>
                      <TableCell className="text-right font-mono text-sm">
                        {formatCents(line.amount_cents)}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            ) : (
              <p className="text-sm text-muted-foreground">No line items.</p>
            )}
          </DialogContent>
        </Dialog>
      </div>
    </AuthGuard>
  );
}