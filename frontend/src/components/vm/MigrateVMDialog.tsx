'use client';

import { useEffect, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { Loader2 } from 'lucide-react';

import { Alert, AlertDescription } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Label } from '@/components/ui/label';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { useToast } from '@/components/ui/use-toast';
import { fabricApi, type FabricNode, type FabricTransfer } from '@/lib/api/fabric';

// Radix Select reserves '' for "no selection"; "the server's default" needs a value.
const DEFAULT_TYPE = 'default';

const TERMINAL_STATUSES: Record<string, true> = { completed: true, failed: true };

export type MigrateVMDialogProps = {
  vmId: string;
  vmName: string;
  // The node currently holding the guest; it is not offered as a target.
  sourceNodeId?: string | null | undefined;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  // Poll interval for the admitted transfer; tests pass a short value.
  pollMs?: number;
};

// Migrating a guest is admitted as a fabric transfer (POST /api/transfers): the
// server measures the link, decides compression, queues the move per link and
// runs it in the background. The transfer is polled until it completes or fails.
export function MigrateVMDialog({
  vmId,
  vmName,
  sourceNodeId,
  open,
  onOpenChange,
  pollMs = 2000,
}: MigrateVMDialogProps) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [nodes, setNodes] = useState<FabricNode[]>([]);
  const [nodesLoading, setNodesLoading] = useState(false);
  const [nodesError, setNodesError] = useState<string | null>(null);
  const [target, setTarget] = useState('');
  const [migrationType, setMigrationType] = useState(DEFAULT_TYPE);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [transfer, setTransfer] = useState<FabricTransfer | null>(null);

  // Each opening resets the form and re-reads the fabric: a node that left or
  // went unreachable must not be offered as a migration target.
  useEffect(() => {
    if (!open) {
      return undefined;
    }
    let cancelled = false;
    setTarget('');
    setMigrationType(DEFAULT_TYPE);
    setError(null);
    setTransfer(null);
    setNodesLoading(true);
    setNodesError(null);
    fabricApi
      .listNodes()
      .then((next) => {
        if (cancelled) return;
        setNodes(next.filter((node) => node.reachable && node.node_id !== sourceNodeId));
      })
      .catch((err: unknown) => {
        if (!cancelled) setNodesError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!cancelled) setNodesLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, sourceNodeId]);

  const transferId = transfer?.transfer_id;
  const transferStatus = transfer?.status;
  const tracking = Boolean(transferId) && !TERMINAL_STATUSES[transferStatus ?? ''];

  // Poll the admitted transfer until it reaches a terminal status. The effect
  // re-runs on every update, so each poll schedules exactly one next poll.
  useEffect(() => {
    if (!tracking || !transferId) {
      return undefined;
    }
    const timer = setTimeout(() => {
      fabricApi
        .getTransfer(transferId)
        .then((next) => {
          setTransfer(next);
          if (next.status === 'completed') {
            toast({ title: 'Migration completed', description: `${vmName} moved to ${next.target_node ?? target}.` });
            void queryClient.invalidateQueries({ queryKey: ['vms'] });
            void queryClient.invalidateQueries({ queryKey: ['vm', vmId] });
            void queryClient.invalidateQueries({ queryKey: ['transfers'] });
          } else if (next.status === 'failed') {
            setError(next.error || 'The migration transfer failed.');
          }
        })
        .catch((err: unknown) => {
          setError(err instanceof Error ? err.message : String(err));
        });
    }, pollMs);
    return () => clearTimeout(timer);
  }, [tracking, transferId, pollMs, toast, queryClient, vmId, vmName, target]);

  const submit = async () => {
    if (!target) {
      setError('Choose a target node.');
      return;
    }
    setError(null);
    setSubmitting(true);
    try {
      const created = await fabricApi.createTransfer({
        vm_id: vmId,
        target_node: target,
        ...(migrationType === DEFAULT_TYPE ? {} : { migration_type: migrationType }),
      });
      setTransfer({
        transfer_id: created.transfer_id,
        status: created.status,
        target_node: target,
        compression: created.compression ?? null,
        eta_seconds: created.eta_seconds ?? null,
      });
      toast({
        title: 'Migration admitted',
        description: `Transfer ${created.transfer_id} is ${created.status}.`,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const started = Boolean(transfer);
  const status = transfer?.status ?? '';

  return (
    <Dialog open={open} onOpenChange={(next) => !submitting && onOpenChange(next)}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Migrate {vmName}</DialogTitle>
          <DialogDescription>
            The move is admitted against the measured link budget and runs in the background; the guest keeps
            running. The source row is retired once the destination registers the VM.
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-4">
          <div className="space-y-2">
            <Label htmlFor="migrate-vm-target">Target node</Label>
            <Select value={target} onValueChange={setTarget} disabled={started || nodesLoading}>
              <SelectTrigger id="migrate-vm-target">
                <SelectValue placeholder="Choose a reachable node" />
              </SelectTrigger>
              <SelectContent>
                {nodes.map((node) => (
                  <SelectItem key={node.node_id} value={node.node_id}>
                    {node.node_id} ({node.arch}, {node.mem_total_mb - node.mem_allocated_mb} MB free)
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            {nodesLoading ? (
              <p className="text-xs text-muted-foreground">
                <Loader2 className="mr-1 inline h-3 w-3 animate-spin" aria-hidden="true" />
                Loading fabric nodes…
              </p>
            ) : nodesError ? (
              <p className="text-xs text-destructive">Fabric nodes could not be listed: {nodesError}</p>
            ) : nodes.length === 0 ? (
              <p className="text-xs text-muted-foreground">
                No other reachable node is registered in the fabric, so there is nowhere to migrate to.
              </p>
            ) : null}
          </div>

          <div className="space-y-2">
            <Label htmlFor="migrate-vm-type">Migration type</Label>
            <Select value={migrationType} onValueChange={setMigrationType} disabled={started}>
              <SelectTrigger id="migrate-vm-type">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={DEFAULT_TYPE}>Server default (live)</SelectItem>
                <SelectItem value="offline">Offline (cold)</SelectItem>
                <SelectItem value="block">Block migration</SelectItem>
              </SelectContent>
            </Select>
          </div>

          {started ? (
            <div className="rounded-md border p-3 text-sm" aria-live="polite">
              <div className="flex items-center gap-2">
                {tracking ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" /> : null}
                <span>
                  Transfer <span className="font-mono text-xs">{transfer?.transfer_id}</span>: {status || 'admitted'}
                </span>
              </div>
              {transfer?.queue_position ? (
                <div className="text-xs text-muted-foreground">
                  Queued behind another transfer on this link (position {transfer.queue_position}).
                </div>
              ) : null}
              {transfer?.compression ? (
                <div className="text-xs text-muted-foreground">Compression: {transfer.compression}</div>
              ) : null}
              {typeof transfer?.eta_seconds === 'number' ? (
                <div className="text-xs text-muted-foreground">
                  Estimated {Math.max(1, Math.round(transfer.eta_seconds))}s.
                </div>
              ) : null}
            </div>
          ) : null}

          {error ? (
            <Alert variant="destructive">
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          ) : null}
        </div>

        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)} disabled={submitting}>
            {started ? 'Close' : 'Cancel'}
          </Button>
          <Button onClick={() => void submit()} disabled={submitting || started || !target}>
            {submitting ? <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" /> : null}
            Migrate
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
