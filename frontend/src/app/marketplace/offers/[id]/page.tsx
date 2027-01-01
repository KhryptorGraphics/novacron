'use client';

export const dynamic = 'force-dynamic';

import { useState } from 'react';
import Link from 'next/link';
import { useParams } from 'next/navigation';
import { ArrowLeft, Building2, Gauge, Loader2, Rocket } from 'lucide-react';

import AuthGuard from '@/components/auth/AuthGuard';
import { DeployDialog } from '@/components/marketplace/DeployDialog';
import { memoryUse } from '@/components/marketplace/OfferCard';
import { RatingStars } from '@/components/marketplace/RatingStars';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Progress } from '@/components/ui/progress';
import { StatusIndicator } from '@/components/ui/status-indicator';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { useOffer } from '@/lib/api/hooks/useMarketplace';
import {
  formatDate,
  formatMemory,
  formatPrice,
  formatThroughput,
  type Offer,
} from '@/lib/api/marketplace';
import { isOperatorRole, useRole } from '@/lib/roles';

function Figure({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border p-3">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="mt-1 font-mono text-sm">{value}</dd>
    </div>
  );
}

function OfferDetail({ offer }: { offer: Offer }) {
  const [deployOpen, setDeployOpen] = useState(false);
  // undefined until mounted: Deploy stays disabled, and the role hint waits.
  const deployRole = useRole(isOperatorRole);
  const canDeploy = deployRole === true;
  const node = offer.node;
  const used = memoryUse(node);
  const reviews = offer.reviews ?? [];

  return (
    <>
      <div className="flex flex-col gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <h1 className="text-3xl font-bold tracking-tight">{offer.title}</h1>
          {offer.status !== 'active' ? <Badge variant="secondary">{offer.status}</Badge> : null}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {node?.arch ? <Badge variant="secondary">{node.arch}</Badge> : null}
          {offer.tags.map((tag) => (
            <Badge key={tag} variant="outline">
              {tag}
            </Badge>
          ))}
          <RatingStars value={offer.rating_avg} count={offer.rating_count} />
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="space-y-6 lg:col-span-2">
          <Card>
            <CardHeader>
              <CardTitle>About this offer</CardTitle>
            </CardHeader>
            <CardContent>
              <p className="whitespace-pre-line text-sm text-muted-foreground">
                {offer.description || 'The operator has not written a description.'}
              </p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Prices</CardTitle>
              <CardDescription>Your order keeps these prices for its whole life, even if the operator changes them.</CardDescription>
            </CardHeader>
            <CardContent>
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Meter</TableHead>
                    <TableHead className="text-right">Price (USD)</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  <TableRow>
                    <TableCell>vCPU hour</TableCell>
                    <TableCell className="text-right font-mono">{formatPrice(offer.usd_per_vcpu_hour)}</TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell>GB of egress</TableCell>
                    <TableCell className="text-right font-mono">{formatPrice(offer.usd_per_gb_egress)}</TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell>Migration</TableCell>
                    <TableCell className="text-right font-mono">{formatPrice(offer.usd_per_migration)}</TableCell>
                  </TableRow>
                </TableBody>
              </Table>
              <p className="mt-3 text-xs text-muted-foreground">
                Largest order: {offer.max_vcpus} vCPUs, {formatMemory(offer.max_memory_mb)} memory, {offer.max_disk_gb} GB
                disk.
              </p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Gauge className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
                Live capacity on {offer.node_id}
              </CardTitle>
              <CardDescription>Read from the node now; link figures come from the fabric&apos;s probes.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              {node ? (
                <>
                  <div className="space-y-1">
                    <div className="flex justify-between text-sm">
                      <span>Memory allocated</span>
                      <span className="text-muted-foreground">
                        {formatMemory(node.mem_total_mb - node.mem_available_mb)} of {formatMemory(node.mem_total_mb)}
                      </span>
                    </div>
                    <Progress value={used ?? 0} className="h-2" aria-label="Memory allocated" />
                  </div>
                  <dl className="grid gap-3 sm:grid-cols-3">
                    <Figure label="Cores" value={String(node.cores)} />
                    <Figure label="Free memory" value={formatMemory(node.mem_available_mb)} />
                    <Figure label="Free storage" value={`${Math.round(node.storage_free_gb)} GB`} />
                    <Figure
                      label="Round trip"
                      value={offer.link?.rtt_ms ? `${offer.link.rtt_ms.toFixed(1)} ms` : 'not measured'}
                    />
                    <Figure
                      label="Throughput"
                      value={offer.link?.throughput_bps ? formatThroughput(offer.link.throughput_bps) : 'not measured'}
                    />
                    <div className="rounded-lg border p-3">
                      <dt className="text-xs text-muted-foreground">Status</dt>
                      <dd className="mt-1">
                        <StatusIndicator
                          variant={node.drain_state ? 'warning' : node.reachable ? 'success' : 'error'}
                          size="sm"
                        >
                          {node.drain_state ? 'In maintenance' : node.reachable ? 'Reachable' : 'Unreachable'}
                        </StatusIndicator>
                      </dd>
                    </div>
                  </dl>
                </>
              ) : (
                <p className="text-sm text-muted-foreground">The node did not report its capacity.</p>
              )}
            </CardContent>
          </Card>
        </div>

        <div className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Building2 className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
                {offer.operator_name || 'Operator'}
              </CardTitle>
              <CardDescription>Runs node {offer.node_id}</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <p className="text-3xl font-bold">
                {formatPrice(offer.usd_per_vcpu_hour)}
                <span className="ml-1 text-sm font-normal text-muted-foreground">/ vCPU hour</span>
              </p>
              <Button
                className="w-full"
                size="lg"
                disabled={!canDeploy || offer.status !== 'active' || !node?.reachable || Boolean(node.drain_state)}
                onClick={() => setDeployOpen(true)}
              >
                <Rocket className="mr-2 h-4 w-4" aria-hidden="true" />
                Deploy
              </Button>
              {deployRole === false ? (
                <p className="text-xs text-muted-foreground">Placing orders needs the operator role.</p>
              ) : null}
            </CardContent>
          </Card>
        </div>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Reviews</CardTitle>
          <CardDescription>
            {offer.rating_count > 0
              ? `${offer.rating_avg.toFixed(1)} out of 5 from ${offer.rating_count} ${offer.rating_count === 1 ? 'review' : 'reviews'}`
              : 'No reviews yet.'}
          </CardDescription>
        </CardHeader>
        {reviews.length > 0 ? (
          <CardContent>
            <ul className="divide-y">
              {reviews.map((review, i) => (
                <li key={`${review.created_at}-${i}`} className="space-y-1 py-3">
                  <div className="flex items-center justify-between gap-2">
                    <RatingStars value={review.rating} />
                    <span className="text-xs text-muted-foreground">{formatDate(review.created_at)}</span>
                  </div>
                  {review.comment ? <p className="text-sm">{review.comment}</p> : null}
                </li>
              ))}
            </ul>
          </CardContent>
        ) : null}
      </Card>

      <DeployDialog offer={offer} open={deployOpen} onOpenChange={setDeployOpen} />
    </>
  );
}

function OfferPageBody() {
  const params = useParams<{ id: string }>();
  const id = typeof params?.id === 'string' ? params.id : '';
  const offer = useOffer(id);

  return (
    <div className="space-y-6 p-4 sm:p-6">
      <Button asChild variant="ghost" size="sm" className="-ml-2">
        <Link href="/marketplace">
          <ArrowLeft className="mr-2 h-4 w-4" aria-hidden="true" />
          All offers
        </Link>
      </Button>
      {offer.isPending ? (
        <div className="flex items-center text-sm text-muted-foreground">
          <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" />
          Loading offer…
        </div>
      ) : null}
      {offer.isError ? (
        <Alert variant="destructive">
          <AlertTitle>Offer could not be loaded</AlertTitle>
          <AlertDescription>{offer.error instanceof Error ? offer.error.message : 'Unknown error'}</AlertDescription>
        </Alert>
      ) : null}
      {offer.data ? <OfferDetail offer={offer.data} /> : null}
    </div>
  );
}

export default function OfferPage() {
  return (
    <AuthGuard>
      <OfferPageBody />
    </AuthGuard>
  );
}
