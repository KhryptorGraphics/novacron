'use client';

import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { AlertTriangle, Loader2, Power, RefreshCw } from 'lucide-react';

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Progress } from '@/components/ui/progress';
import { StatusIndicator } from '@/components/ui/status-indicator';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { useToast } from '@/components/ui/use-toast';
import { fabricApi } from '@/lib/api/fabric';
import { opsApi, type DrainResult } from '@/lib/api/ops';

const DRAIN_POLL_MS = 2500;

const DRAIN_BADGE: Record<string, 'default' | 'secondary' | 'success' | 'destructive' | 'outline'> = {
  active: 'outline',
  draining: 'secondary',
  drained: 'success',
};

function formatGiB(megabytes: number | null | undefined): string {
  if (typeof megabytes !== 'number' || !Number.isFinite(megabytes)) {
    return '—';
  }
  return `${(megabytes / 1024).toFixed(1)} GiB`;
}

function formatGB(gigabytes: number | null | undefined): string {
  if (typeof gigabytes !== 'number' || !Number.isFinite(gigabytes)) {
    return '—';
  }
  return `${gigabytes.toLocaleString('en-US')} GB`;
}

function formatRate(bitsPerSecond: number | null | undefined): string {
  if (typeof bitsPerSecond !== 'number' || !Number.isFinite(bitsPerSecond) || bitsPerSecond <= 0) {
    return 'not measured';
  }
  const units = ['bit/s', 'Kbit/s', 'Mbit/s', 'Gbit/s', 'Tbit/s'];
  let scaled = bitsPerSecond;
  let unit = 0;
  while (scaled >= 1000 && unit < units.length - 1) {
    scaled /= 1000;
    unit += 1;
  }
  return `${scaled.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`;
}

export default function NodeMaintenancePanel() {
  const { toast } = useToast();
  const queryClient = useQueryClient();

  const [selectedNode, setSelectedNode] = useState<string | null>(null);
  const [drainTarget, setDrainTarget] = useState<string | null>(null);
  const [drainResult, setDrainResult] = useState<DrainResult | null>(null);
  const [drainError, setDrainError] = useState<string | null>(null);

  const clusterQuery = useQuery({
    queryKey: ['admin', 'cluster'],
    queryFn: opsApi.getCluster,
    refetchInterval: 15000,
  });

  const nodesQuery = useQuery({
    queryKey: ['admin', 'cluster-nodes'],
    queryFn: fabricApi.listNodes,
    refetchInterval: 15000,
  });

  const linksQuery = useQuery({
    queryKey: ['admin', 'cluster-links'],
    queryFn: opsApi.listClusterLinks,
    refetchInterval: 15000,
  });

  const detailQuery = useQuery({
    queryKey: ['admin', 'node', selectedNode],
    queryFn: () => opsApi.getNode(selectedNode as string),
    enabled: selectedNode !== null,
    refetchInterval: (query) => (query.state.data?.drain_state === 'draining' ? DRAIN_POLL_MS : false),
    retry: false,
  });

  const drain = useMutation({
    mutationFn: (nodeId: string) => opsApi.drainNode(nodeId),
    onSuccess: (result) => {
      setDrainError(null);
      setDrainResult(result);
      setSelectedNode(result.node_id);
      void queryClient.invalidateQueries({ queryKey: ['admin', 'node', result.node_id] });
      void queryClient.invalidateQueries({ queryKey: ['admin', 'cluster-nodes'] });
      toast({
        title: 'Drain started',
        description: `${result.vms_queued} of ${result.vms_total} VMs queued for migration.`,
      });
    },
    onError: (error: Error) => {
      // 409 when the node is already draining; 404 for an unknown node.
      setDrainError(error.message);
    },
  });

  const nodes = nodesQuery.data ?? [];
  const aggregate = clusterQuery.data?.aggregate;
  const links = linksQuery.data ?? [];
  const detail = detailQuery.data;
  const clusterError = clusterQuery.error ?? nodesQuery.error ?? linksQuery.error;

  const handleDrainConfirm = () => {
    if (!drainTarget) {
      return;
    }
    drain.mutate(drainTarget);
    setDrainTarget(null);
  };

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <CardTitle>Cluster aggregate</CardTitle>
          <CardDescription>
            {clusterQuery.data?.note ??
              'The aggregate is the sum of independent nodes, not one shared pool a VM can span.'}
          </CardDescription>
        </CardHeader>
        <CardContent>
          {clusterError ? (
            <Alert variant="destructive">
              <AlertTriangle className="h-4 w-4" />
              <AlertTitle>Cluster inventory failed</AlertTitle>
              <AlertDescription>
                {clusterError instanceof Error ? clusterError.message : 'Failed to load cluster inventory.'}
              </AlertDescription>
            </Alert>
          ) : aggregate ? (
            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <div>
                <p className="text-sm text-muted-foreground">Nodes reachable</p>
                <p className="text-2xl font-semibold">
                  {aggregate.nodes_reachable}/{aggregate.nodes_total}
                </p>
              </div>
              <div>
                <p className="text-sm text-muted-foreground">Cores</p>
                <p className="text-2xl font-semibold">{aggregate.cores}</p>
              </div>
              <div>
                <p className="text-sm text-muted-foreground">Memory allocated</p>
                <p className="text-2xl font-semibold">
                  {formatGiB(aggregate.mem_allocated_mb)} / {formatGiB(aggregate.mem_total_mb)}
                </p>
              </div>
              <div>
                <p className="text-sm text-muted-foreground">Storage free</p>
                <p className="text-2xl font-semibold">
                  {formatGB(aggregate.storage_free_gb)} / {formatGB(aggregate.storage_total_gb)}
                </p>
              </div>
            </div>
          ) : (
            <p className="flex items-center text-sm text-muted-foreground">
              <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              Loading cluster inventory…
            </p>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          <div>
            <CardTitle>Nodes</CardTitle>
            <CardDescription>
              Per-node capacity, reachability and drain state. Draining moves every drainable VM off the
              node through the transfer machinery.
            </CardDescription>
          </div>
          <Button
            variant="outline"
            onClick={() => {
              void queryClient.invalidateQueries({ queryKey: ['admin', 'cluster'] });
              void queryClient.invalidateQueries({ queryKey: ['admin', 'cluster-nodes'] });
              void queryClient.invalidateQueries({ queryKey: ['admin', 'cluster-links'] });
              if (selectedNode) {
                void queryClient.invalidateQueries({ queryKey: ['admin', 'node', selectedNode] });
              }
            }}
          >
            <RefreshCw className="mr-2 h-4 w-4" />
            Refresh
          </Button>
        </CardHeader>
        <CardContent className="space-y-4">
          {drainError ? (
            <Alert variant="destructive">
              <AlertTriangle className="h-4 w-4" />
              <AlertTitle>Drain was refused</AlertTitle>
              <AlertDescription>{drainError}</AlertDescription>
            </Alert>
          ) : null}

          {nodes.length === 0 && !nodesQuery.isLoading ? (
            <p className="text-sm text-muted-foreground">
              No nodes are registered in this fabric yet.
            </p>
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Node</TableHead>
                  <TableHead>Arch</TableHead>
                  <TableHead>Cores</TableHead>
                  <TableHead>Memory</TableHead>
                  <TableHead>Storage free</TableHead>
                  <TableHead>VMs</TableHead>
                  <TableHead>Reachable</TableHead>
                  <TableHead>Drain</TableHead>
                  <TableHead className="text-right">Actions</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {nodes.map((node) => {
                  const memoryPct =
                    node.mem_total_mb > 0
                      ? Math.min(100, Math.round((node.mem_allocated_mb / node.mem_total_mb) * 100))
                      : 0;
                  return (
                    <TableRow key={node.node_id}>
                      <TableCell className="font-mono text-xs">{node.node_id}</TableCell>
                      <TableCell className="text-xs">{node.arch || '—'}</TableCell>
                      <TableCell className="text-xs">{node.cores}</TableCell>
                      <TableCell className="min-w-[10rem] text-xs">
                        <div className="space-y-1">
                          <span>
                            {formatGiB(node.mem_allocated_mb)} / {formatGiB(node.mem_total_mb)}
                          </span>
                          <Progress value={memoryPct} aria-label={`${node.node_id} memory allocated`} />
                        </div>
                      </TableCell>
                      <TableCell className="text-xs">{formatGB(node.storage_free_gb)}</TableCell>
                      <TableCell className="text-xs">{node.vm_count ?? '—'}</TableCell>
                      <TableCell>
                        <StatusIndicator variant={node.reachable ? 'success' : 'error'} size="sm">
                          {node.reachable ? 'reachable' : 'unreachable'}
                        </StatusIndicator>
                      </TableCell>
                      <TableCell>
                        {selectedNode === node.node_id && detail ? (
                          <Badge variant={DRAIN_BADGE[detail.drain_state] ?? 'outline'}>
                            {detail.drain_state}
                          </Badge>
                        ) : (
                          <span className="text-xs text-muted-foreground">—</span>
                        )}
                      </TableCell>
                      <TableCell className="text-right">
                        <div className="flex justify-end gap-2">
                          <Button variant="outline" size="sm" onClick={() => setSelectedNode(node.node_id)}>
                            Inspect
                          </Button>
                          <Button
                            variant="outline"
                            size="sm"
                            onClick={() => {
                              setDrainTarget(node.node_id);
                              setDrainError(null);
                            }}
                          >
                            <Power className="mr-1 h-3 w-3" />
                            Drain
                          </Button>
                        </div>
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          )}

          {selectedNode ? (
            <div className="rounded-lg border p-4">
              <div className="flex flex-col gap-2 md:flex-row md:items-center md:justify-between">
                <div>
                  <p className="font-medium">Node {selectedNode}</p>
                  <p className="text-sm text-muted-foreground">
                    {detail
                      ? `${detail.vm_count} VMs · drain state ${detail.drain_state}`
                      : detailQuery.error instanceof Error
                        ? detailQuery.error.message
                        : 'Loading node detail…'}
                  </p>
                </div>
                {detail?.drain_state === 'draining' ? (
                  <StatusIndicator variant="pending" size="sm">
                    draining, polling every {DRAIN_POLL_MS / 1000}s
                  </StatusIndicator>
                ) : null}
              </div>
              {drainResult && drainResult.node_id === selectedNode ? (
                <div className="mt-3 space-y-2 text-sm">
                  <p>
                    Queued {drainResult.vms_queued} of {drainResult.vms_total} · unplaced{' '}
                    {drainResult.vms_unplaced} · duplicating {drainResult.vms_duplicating} · migrations{' '}
                    {drainResult.migration_ids.length}
                  </p>
                  {detail?.drain_state === 'drained' ? (
                    <Alert>
                      <AlertTitle>Drain complete</AlertTitle>
                      <AlertDescription>
                        Every drainable VM has moved off {selectedNode}; the node is marked drained.
                      </AlertDescription>
                    </Alert>
                  ) : null}
                </div>
              ) : null}
            </div>
          ) : null}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Link quality</CardTitle>
          <CardDescription>
            Directional throughput and heartbeat RTT per peer. A stale measurement is not trusted for
            placement.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {links.length === 0 ? (
            <p className="text-sm text-muted-foreground">
              No peer measurements yet; they appear after the first heartbeat and probe.
            </p>
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Peer</TableHead>
                  <TableHead>RTT</TableHead>
                  <TableHead>Inbound</TableHead>
                  <TableHead>Outbound</TableHead>
                  <TableHead>Last heartbeat</TableHead>
                  <TableHead>Fresh</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {links.map((link) => (
                  <TableRow key={link.node_id}>
                    <TableCell className="font-mono text-xs">{link.node_id}</TableCell>
                    <TableCell className="text-xs">
                      {typeof link.rtt_ms === 'number' ? `${link.rtt_ms.toFixed(1)} ms` : 'not measured'}
                    </TableCell>
                    <TableCell className="text-xs">
                      {formatRate(link.inbound?.throughput_bps)}
                      {link.inbound?.stale ? ' (stale)' : ''}
                    </TableCell>
                    <TableCell className="text-xs">
                      {formatRate(link.outbound?.throughput_bps)}
                      {link.outbound?.stale ? ' (stale)' : ''}
                    </TableCell>
                    <TableCell className="text-xs">
                      {link.last_heartbeat ? new Date(link.last_heartbeat).toLocaleString() : '—'}
                    </TableCell>
                    <TableCell>
                      <StatusIndicator variant={link.stale ? 'warning' : 'success'} size="sm">
                        {link.stale ? 'stale' : 'fresh'}
                      </StatusIndicator>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>

      <Dialog open={drainTarget !== null} onOpenChange={(open) => (!open ? setDrainTarget(null) : undefined)}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Drain node {drainTarget}</DialogTitle>
            <DialogDescription>
              Every drainable VM is moved to a same-architecture peer, starting with the one with the
              median measured bandwidth. The node then stops accepting new VMs. This cannot be undone
              from this dialog.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setDrainTarget(null)}>
              Cancel
            </Button>
            <Button variant="destructive" onClick={handleDrainConfirm} disabled={drain.isPending}>
              {drain.isPending ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : null}
              Start drain
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
