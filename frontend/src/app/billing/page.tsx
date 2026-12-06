'use client';

export const dynamic = 'force-dynamic';

import { useCallback, useEffect, useState } from 'react';
import { useSearchParams } from 'next/navigation';
import { Activity, ArrowLeftRight, DollarSign, Gauge, HardDrive, Loader2, Receipt, RefreshCw } from 'lucide-react';

import AuthGuard from '@/components/auth/AuthGuard';
import { LoadMoreButton } from '@/components/marketplace/LoadMoreButton';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { buildApiUrl } from '@/lib/api/origin';
import { authService } from '@/lib/auth';
import { billingApi, type Invoice, type InvoiceLine } from '@/lib/api/billing';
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

function formatUsd(value: number | null | undefined): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return '—';
  }

  return value.toLocaleString('en-US', {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits: 2,
    maximumFractionDigits: 4,
  });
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
  const paidNotice = searchParams.get('paid') === '1';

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

  const totals = summary?.totals ?? null;
  const hasActivity = usageTotal(summary) > 0;
  const unpriced = isUnpriced(summary?.rate_card);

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
            <Badge variant="outline">Read Only</Badge>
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
                description={`${formatNumber(totals?.vcpu_seconds, 0)} vCPU seconds from VM row timestamps.`}
                icon={<Gauge className="h-4 w-4 text-muted-foreground" />}
              />
              <MetricCard
                title="Estimated cost (USD)"
                value={formatUsd(totals?.estimated_cost_usd)}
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

        {paidNotice ? (
          <Alert>
            <Receipt className="h-4 w-4" />
            <AlertTitle>Payment confirmed</AlertTitle>
            <AlertDescription>
              Stripe reported this invoice paid. The list below has been refreshed.
            </AlertDescription>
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
                        {formatCents(Math.round(line.unit_price_usd * 100))}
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