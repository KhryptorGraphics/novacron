'use client';

import { useCallback, useEffect, useState } from 'react';

import { Alert, AlertDescription } from '@/components/ui/alert';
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
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { useToast } from '@/components/ui/use-toast';
import {
  backupVM,
  deleteVMBackup,
  listVMBackups,
  restoreVMBackup,
  type VMBackup,
  type VMBackupStatus,
} from '@/lib/api/vms';

// While a backup is running the list is refreshed on this interval.
const RUNNING_POLL_MS = 3000;

const statusVariant: Record<VMBackupStatus, 'default' | 'secondary' | 'destructive'> = {
  completed: 'default',
  running: 'secondary',
  failed: 'destructive',
};

export function formatBytes(bytes: number): string {
  if (!bytes) return '-';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`;
}

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export type VMBackupsCardProps = {
  vmId: string;
  // Back up, restore and delete need the operator role; the server enforces it.
  canOperate: boolean;
};

export function VMBackupsCard({ vmId, canOperate }: VMBackupsCardProps) {
  const { toast } = useToast();
  const [backups, setBackups] = useState<VMBackup[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);

  const [restoreTarget, setRestoreTarget] = useState<VMBackup | null>(null);
  const [restoreName, setRestoreName] = useState('');
  const [restoreError, setRestoreError] = useState<string | null>(null);
  const [restoring, setRestoring] = useState(false);

  const [deleteTarget, setDeleteTarget] = useState<VMBackup | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);

  const refresh = useCallback(async () => {
    try {
      setBackups(await listVMBackups(vmId));
      setLoadError(null);
    } catch (err) {
      setLoadError(errorText(err));
    } finally {
      setLoading(false);
    }
  }, [vmId]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const anyRunning = backups.some((b) => b.status === 'running');
  useEffect(() => {
    if (!anyRunning) return undefined;
    const timer = setTimeout(() => {
      void refresh();
    }, RUNNING_POLL_MS);
    return () => clearTimeout(timer);
  }, [anyRunning, backups, refresh]);

  // Each action clears its busy flag before the list refresh, so the refreshed
  // list is the last thing that changes.
  const startBackup = async () => {
    setStarting(true);
    let started = false;
    try {
      await backupVM(vmId);
      started = true;
      toast({ title: 'Backup started', description: 'The guest is paused while its disk is copied.' });
    } catch (err) {
      toast({ title: 'Backup failed', description: errorText(err), variant: 'destructive' });
    } finally {
      setStarting(false);
    }
    if (started) await refresh();
  };

  const openRestore = (backup: VMBackup) => {
    setRestoreTarget(backup);
    setRestoreName(`${backup.vm_name}-restore`);
    setRestoreError(null);
  };

  const submitRestore = async () => {
    if (!restoreTarget) return;
    const name = restoreName.trim();
    if (!name) {
      setRestoreError('Enter a name for the restored VM.');
      return;
    }
    setRestoring(true);
    try {
      const vm = await restoreVMBackup(restoreTarget.id, name);
      toast({ title: 'Backup restored', description: `Created VM ${vm.name} (${vm.id}).` });
      setRestoreTarget(null);
    } catch (err) {
      setRestoreError(errorText(err));
    } finally {
      setRestoring(false);
    }
  };

  const submitDelete = async () => {
    if (!deleteTarget) return;
    setDeleting(true);
    let removed = false;
    try {
      await deleteVMBackup(deleteTarget.id);
      removed = true;
      toast({ title: 'Backup deleted' });
      setDeleteTarget(null);
    } catch (err) {
      setDeleteError(errorText(err));
    } finally {
      setDeleting(false);
    }
    if (removed) await refresh();
  };

  return (
    <Card>
      <CardHeader className="flex flex-row items-start justify-between gap-4 space-y-0">
        <div className="space-y-1.5">
          <CardTitle>Backups</CardTitle>
          <CardDescription>
            Full copies of this VM&apos;s disk, taken with the guest paused. A backup restores on the node that holds it.
          </CardDescription>
        </div>
        <Button size="sm" onClick={() => void startBackup()} disabled={!canOperate || starting || anyRunning}>
          {starting ? 'Starting...' : 'Back up now'}
        </Button>
      </CardHeader>
      <CardContent className="space-y-4">
        {loadError ? (
          <Alert variant="destructive">
            <AlertDescription>Failed to load backups: {loadError}</AlertDescription>
          </Alert>
        ) : null}
        {loading ? (
          <p className="text-sm text-muted-foreground">Loading backups...</p>
        ) : backups.length === 0 && !loadError ? (
          <p className="text-sm text-muted-foreground">No backups yet.</p>
        ) : backups.length > 0 ? (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Created</TableHead>
                <TableHead>Status</TableHead>
                <TableHead>Size</TableHead>
                <TableHead>Node</TableHead>
                <TableHead className="text-right">Actions</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {backups.map((backup) => (
                <TableRow key={backup.id}>
                  <TableCell>{new Date(backup.created_at).toLocaleString()}</TableCell>
                  <TableCell>
                    <Badge variant={statusVariant[backup.status]}>{backup.status}</Badge>
                    {backup.status === 'failed' && backup.error ? (
                      <div className="mt-1 text-xs text-muted-foreground">{backup.error}</div>
                    ) : null}
                  </TableCell>
                  <TableCell>{formatBytes(backup.size_bytes)}</TableCell>
                  <TableCell>{backup.node_id}</TableCell>
                  <TableCell className="space-x-2 text-right">
                    <Button
                      size="sm"
                      variant="secondary"
                      onClick={() => openRestore(backup)}
                      disabled={!canOperate || backup.status !== 'completed'}
                      aria-label={`Restore backup from ${new Date(backup.created_at).toLocaleString()}`}
                    >
                      Restore
                    </Button>
                    <Button
                      size="sm"
                      variant="destructive"
                      onClick={() => {
                        setDeleteTarget(backup);
                        setDeleteError(null);
                      }}
                      disabled={!canOperate || backup.status === 'running'}
                      aria-label={`Delete backup from ${new Date(backup.created_at).toLocaleString()}`}
                    >
                      Delete
                    </Button>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        ) : null}
      </CardContent>

      <Dialog open={restoreTarget !== null} onOpenChange={(open) => { if (!open) setRestoreTarget(null); }}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Restore backup</DialogTitle>
            <DialogDescription>
              Creates a new VM on node {restoreTarget?.node_id} from this backup. The original VM is not changed.
            </DialogDescription>
          </DialogHeader>
          <form
            className="space-y-4"
            onSubmit={(event) => {
              event.preventDefault();
              void submitRestore();
            }}
          >
            <div className="space-y-2">
              <Label htmlFor="restore-vm-name">New VM name</Label>
              <Input
                id="restore-vm-name"
                value={restoreName}
                onChange={(event) => setRestoreName(event.target.value)}
              />
            </div>
            {restoreError ? (
              <Alert variant="destructive">
                <AlertDescription>{restoreError}</AlertDescription>
              </Alert>
            ) : null}
            <DialogFooter>
              <Button type="button" variant="outline" onClick={() => setRestoreTarget(null)}>
                Cancel
              </Button>
              <Button type="submit" disabled={restoring}>
                {restoring ? 'Restoring...' : 'Restore'}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>

      <Dialog open={deleteTarget !== null} onOpenChange={(open) => { if (!open) setDeleteTarget(null); }}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Delete backup</DialogTitle>
            <DialogDescription>
              The backup file is removed from node {deleteTarget?.node_id}. This cannot be undone.
            </DialogDescription>
          </DialogHeader>
          {deleteError ? (
            <Alert variant="destructive">
              <AlertDescription>{deleteError}</AlertDescription>
            </Alert>
          ) : null}
          <DialogFooter>
            <Button type="button" variant="outline" onClick={() => setDeleteTarget(null)}>
              Cancel
            </Button>
            <Button type="button" variant="destructive" onClick={() => void submitDelete()} disabled={deleting}>
              {deleting ? 'Deleting...' : 'Delete backup'}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </Card>
  );
}

export default VMBackupsCard;
