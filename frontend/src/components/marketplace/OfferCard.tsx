'use client';

import Link from 'next/link';
import { Cpu, HardDrive, Rocket } from 'lucide-react';

import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from '@/components/ui/card';
import { Progress } from '@/components/ui/progress';
import { StatusIndicator } from '@/components/ui/status-indicator';
import { RatingStars } from '@/components/marketplace/RatingStars';
import { formatMemory, formatPrice, type Offer } from '@/lib/api/marketplace';

export interface OfferCardProps {
  offer: Offer;
  onDeploy?: ((offer: Offer) => void) | undefined;
}

// memoryUse is the share of the node's memory already allocated, in percent.
export function memoryUse(node: Offer['node']): number | null {
  if (!node || node.mem_total_mb <= 0) return null;
  const used = node.mem_total_mb - node.mem_available_mb;
  return Math.min(100, Math.max(0, (used / node.mem_total_mb) * 100));
}

export function OfferCard({ offer, onDeploy }: OfferCardProps) {
  const used = memoryUse(offer.node);
  const reachable = offer.node?.reachable ?? false;

  return (
    <Card className="flex h-full flex-col">
      <CardHeader className="space-y-2">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <CardTitle className="truncate text-lg">
              <Link href={`/marketplace/offers/${encodeURIComponent(offer.id)}`} className="hover:underline">
                {offer.title}
              </Link>
            </CardTitle>
            <CardDescription className="truncate">by {offer.operator_name || 'unknown operator'}</CardDescription>
          </div>
          {offer.node?.arch ? <Badge variant="secondary">{offer.node.arch}</Badge> : null}
        </div>
        {offer.tags.length > 0 ? (
          <ul className="flex flex-wrap gap-1" aria-label="Tags">
            {offer.tags.map((tag) => (
              <li key={tag}>
                <Badge variant="outline">{tag}</Badge>
              </li>
            ))}
          </ul>
        ) : null}
      </CardHeader>
      <CardContent className="flex-1 space-y-4">
        <div>
          <p className="text-2xl font-bold tracking-tight">
            {formatPrice(offer.usd_per_vcpu_hour)}
            <span className="ml-1 text-sm font-normal text-muted-foreground">/ vCPU hour</span>
          </p>
          <p className="text-xs text-muted-foreground">
            {formatPrice(offer.usd_per_gb_egress)} / GB egress · {formatPrice(offer.usd_per_migration)} / migration
          </p>
        </div>

        <div className="space-y-1">
          <div className="flex items-center justify-between text-xs text-muted-foreground">
            <span className="flex items-center gap-1">
              <Cpu className="h-3 w-3" aria-hidden="true" />
              Memory allocated
            </span>
            <span>
              {offer.node
                ? `${formatMemory(offer.node.mem_total_mb - offer.node.mem_available_mb)} of ${formatMemory(offer.node.mem_total_mb)}`
                : 'unknown'}
            </span>
          </div>
          <Progress
            value={used ?? 0}
            className="h-2"
            aria-label={`Memory allocated on node ${offer.node_id}`}
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="flex items-center gap-1 text-muted-foreground">
            <HardDrive className="h-3 w-3" aria-hidden="true" />
            {offer.node ? `${offer.node.storage_free_gb.toLocaleString('en-US', { maximumFractionDigits: 0 })} GB free` : 'storage unknown'}
          </span>
          <StatusIndicator variant={reachable ? 'success' : 'error'} size="sm">
            {reachable ? 'Reachable' : 'Unreachable'}
          </StatusIndicator>
        </div>

        <RatingStars value={offer.rating_avg} count={offer.rating_count} />
      </CardContent>
      <CardFooter className="gap-2">
        <Button
          className="flex-1"
          onClick={() => onDeploy?.(offer)}
          disabled={!reachable || !onDeploy}
          aria-label={`Deploy ${offer.title}`}
        >
          <Rocket className="mr-2 h-4 w-4" aria-hidden="true" />
          Deploy
        </Button>
        <Button asChild variant="outline" className="flex-1">
          <Link href={`/marketplace/offers/${encodeURIComponent(offer.id)}`} aria-label={`Details for ${offer.title}`}>
            Details
          </Link>
        </Button>
      </CardFooter>
    </Card>
  );
}
