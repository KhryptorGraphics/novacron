'use client';

export const dynamic = 'force-dynamic';

import { useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import { usePathname, useRouter, useSearchParams } from 'next/navigation';
import { PackageSearch, RefreshCw, Search, Store } from 'lucide-react';

import AuthGuard from '@/components/auth/AuthGuard';
import { DeployDialog } from '@/components/marketplace/DeployDialog';
import { LabeledSlider } from '@/components/marketplace/LabeledSlider';
import { OfferCard } from '@/components/marketplace/OfferCard';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardFooter, CardHeader } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Skeleton } from '@/components/ui/skeleton';
import { useOffers } from '@/lib/api/hooks/useMarketplace';
import { LoadMoreButton } from '@/components/marketplace/LoadMoreButton';
import { type Offer, type OfferFilter, type OfferSort } from '@/lib/api/marketplace';
import { isOperatorRole, useRole } from '@/lib/roles';

const ANY_ARCH = 'any';
const MAX_VCPU_FILTER = 64;
const SORTS: { value: OfferSort; label: string }[] = [
  { value: 'price', label: 'Lowest vCPU price' },
  { value: 'rating', label: 'Best rated' },
  { value: 'capacity', label: 'Most free memory' },
];

type Filters = {
  q: string;
  arch: string;
  minVcpus: number;
  maxPrice: string;
  sort: OfferSort;
};

const EMPTY_FILTERS: Filters = { q: '', arch: '', minVcpus: 0, maxPrice: '', sort: 'price' };

function filtersFromParams(params: URLSearchParams | null): Filters {
  if (!params) return EMPTY_FILTERS;
  const sort = params.get('sort');
  const minVcpus = Number.parseInt(params.get('min_vcpus') ?? '', 10);
  return {
    q: params.get('q') ?? '',
    arch: params.get('arch') ?? '',
    minVcpus: Number.isFinite(minVcpus) && minVcpus > 0 ? Math.min(minVcpus, MAX_VCPU_FILTER) : 0,
    maxPrice: params.get('max_price') ?? '',
    sort: SORTS.some((s) => s.value === sort) ? (sort as OfferSort) : 'price',
  };
}

function toOfferFilter(f: Filters): OfferFilter {
  const maxPrice = Number.parseFloat(f.maxPrice);
  return {
    q: f.q.trim() || undefined,
    arch: f.arch || undefined,
    min_vcpus: f.minVcpus || undefined,
    max_price: Number.isFinite(maxPrice) && maxPrice >= 0 ? maxPrice : undefined,
    sort: f.sort,
  };
}

function toQueryString(f: Filters): string {
  const params = new URLSearchParams();
  if (f.q) params.set('q', f.q);
  if (f.arch) params.set('arch', f.arch);
  if (f.minVcpus) params.set('min_vcpus', String(f.minVcpus));
  if (f.maxPrice) params.set('max_price', f.maxPrice);
  if (f.sort !== 'price') params.set('sort', f.sort);
  const query = params.toString();
  return query ? `?${query}` : '';
}

function isFiltered(f: Filters): boolean {
  return Boolean(f.q || f.arch || f.minVcpus || f.maxPrice);
}

// useDebounced returns value after it has stopped changing for delay ms, so
// typing in the search box does not send one request per keystroke.
function useDebounced<T>(value: T, delay: number): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value), delay);
    return () => clearTimeout(timer);
  }, [value, delay]);
  return debounced;
}

function OfferSkeleton() {
  return (
    <Card aria-hidden="true">
      <CardHeader className="space-y-2">
        <Skeleton className="h-5 w-2/3" />
        <Skeleton className="h-4 w-1/3" />
      </CardHeader>
      <CardContent className="space-y-3">
        <Skeleton className="h-8 w-1/2" />
        <Skeleton className="h-2 w-full" />
        <Skeleton className="h-4 w-1/4" />
      </CardContent>
      <CardFooter className="gap-2">
        <Skeleton className="h-10 flex-1" />
        <Skeleton className="h-10 flex-1" />
      </CardFooter>
    </Card>
  );
}

function MarketplaceBrowser() {
  const router = useRouter();
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const [filters, setFilters] = useState<Filters>(() => filtersFromParams(searchParams));
  const [deployOffer, setDeployOffer] = useState<Offer | null>(null);
  // Deploy stays hidden until the role is read after mount.
  const canDeploy = useRole(isOperatorRole) === true;

  const debounced = useDebounced(filters, 300);
  const offerFilter = useMemo(() => toOfferFilter(debounced), [debounced]);
  const offers = useOffers(offerFilter);

  // Filters live in the URL so a filtered view can be shared or reloaded.
  useEffect(() => {
    router.replace(`${pathname ?? '/marketplace'}${toQueryString(debounced)}`, { scroll: false });
  }, [debounced, pathname, router]);

  const update = (patch: Partial<Filters>) => setFilters((prev) => ({ ...prev, ...patch }));
  const list = offers.data ?? [];

  return (
    <div className="space-y-6 p-4 sm:p-6">
      <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
        <div>
          <h1 className="flex items-center gap-2 text-3xl font-bold tracking-tight">
            <Store className="h-7 w-7 text-primary" aria-hidden="true" />
            Marketplace
          </h1>
          <p className="text-muted-foreground">
            Rent KVM capacity on fabric nodes run by other operators, billed by the hour at their listed prices.
          </p>
        </div>
        <div className="flex gap-2">
          <Button asChild variant="outline">
            <Link href="/marketplace/orders">My orders</Link>
          </Button>
          <Button asChild variant="outline">
            <Link href="/marketplace/sell">Sell capacity</Link>
          </Button>
        </div>
      </div>

      <section
        aria-label="Filters"
        className="grid gap-4 rounded-lg border bg-card p-4 sm:grid-cols-2 lg:grid-cols-[2fr_1fr_1.5fr_1fr_1.2fr]"
      >
        <div className="space-y-2">
          <Label htmlFor="offer-search">Search</Label>
          <div className="relative">
            <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" aria-hidden="true" />
            <Input
              id="offer-search"
              type="search"
              className="pl-9"
              placeholder="Title, description or tag"
              value={filters.q}
              onChange={(e) => update({ q: e.target.value })}
            />
          </div>
        </div>
        <div className="space-y-2">
          <Label htmlFor="offer-arch">Architecture</Label>
          <Select value={filters.arch || ANY_ARCH} onValueChange={(v) => update({ arch: v === ANY_ARCH ? '' : v })}>
            <SelectTrigger id="offer-arch" aria-label="Architecture">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ANY_ARCH}>Any</SelectItem>
              <SelectItem value="amd64">amd64</SelectItem>
              <SelectItem value="arm64">arm64</SelectItem>
            </SelectContent>
          </Select>
        </div>
        <div className="space-y-2">
          <div className="flex justify-between text-sm font-medium">
            <span>Minimum vCPUs</span>
            <span className="text-muted-foreground">{filters.minVcpus || 'Any'}</span>
          </div>
          <LabeledSlider
            label="Minimum vCPUs"
            value={filters.minVcpus}
            min={0}
            max={MAX_VCPU_FILTER}
            valueText={filters.minVcpus ? `${filters.minVcpus} vCPUs` : 'Any'}
            onValueChange={(minVcpus) => update({ minVcpus })}
          />
        </div>
        <div className="space-y-2">
          <Label htmlFor="offer-max-price">Max $ / vCPU hour</Label>
          <Input
            id="offer-max-price"
            type="number"
            min={0}
            step="0.001"
            placeholder="No limit"
            value={filters.maxPrice}
            onChange={(e) => update({ maxPrice: e.target.value })}
          />
        </div>
        <div className="space-y-2">
          <Label htmlFor="offer-sort">Sort by</Label>
          <Select value={filters.sort} onValueChange={(v) => update({ sort: v as OfferSort })}>
            <SelectTrigger id="offer-sort" aria-label="Sort by">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {SORTS.map((s) => (
                <SelectItem key={s.value} value={s.value}>
                  {s.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      </section>

      {offers.isError ? (
        <Alert variant="destructive">
          <AlertTitle>Offers could not be loaded</AlertTitle>
          <AlertDescription className="flex flex-wrap items-center justify-between gap-3">
            <span>{offers.error instanceof Error ? offers.error.message : 'Unknown error'}</span>
            <Button variant="outline" size="sm" onClick={() => void offers.refetch()}>
              <RefreshCw className="mr-2 h-4 w-4" aria-hidden="true" />
              Retry
            </Button>
          </AlertDescription>
        </Alert>
      ) : null}

      {offers.isLoading ? (
        <div className="grid gap-6 sm:grid-cols-2 xl:grid-cols-3" aria-busy="true">
          <span className="sr-only">Loading offers…</span>
          {[0, 1, 2].map((i) => (
            <OfferSkeleton key={i} />
          ))}
        </div>
      ) : null}

      {offers.isSuccess && list.length === 0 ? (
        <div className="flex flex-col items-center justify-center gap-3 rounded-lg border border-dashed p-12 text-center">
          <PackageSearch className="h-10 w-10 text-muted-foreground" aria-hidden="true" />
          <h2 className="text-lg font-semibold">No offers match</h2>
          <p className="max-w-md text-sm text-muted-foreground">
            {isFiltered(filters)
              ? 'Nothing listed fits these filters. Widen them or clear them to see every active offer.'
              : 'No operator has an active offer yet. Check back later, or list your own capacity.'}
          </p>
          {isFiltered(filters) ? (
            <Button variant="outline" onClick={() => setFilters({ ...EMPTY_FILTERS, sort: filters.sort })}>
              Clear filters
            </Button>
          ) : null}
        </div>
      ) : null}

      {list.length > 0 ? (
        <section aria-label="Offers" className="grid gap-6 sm:grid-cols-2 xl:grid-cols-3">
          {list.map((offer) => (
            <OfferCard key={offer.id} offer={offer} onDeploy={canDeploy ? setDeployOffer : undefined} />
          ))}
        </section>
      ) : null}

      <LoadMoreButton
        hasMore={offers.hasMore}
        loading={offers.isLoadingMore}
        onLoadMore={offers.loadMore}
        label="Load more offers"
      />

      <DeployDialog
        offer={deployOffer}
        open={deployOffer !== null}
        onOpenChange={(open) => {
          if (!open) setDeployOffer(null);
        }}
      />
    </div>
  );
}

export default function MarketplacePage() {
  return (
    <AuthGuard>
      <MarketplaceBrowser />
    </AuthGuard>
  );
}
