'use client';

import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { AlertTriangle, DatabaseBackup, Loader2, Upload } from 'lucide-react';

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { useToast } from '@/components/ui/use-toast';
import { opsApi, type BackupImportResult } from '@/lib/api/ops';

const BACKUP_STATUS_BADGE: Record<string, 'default' | 'secondary' | 'success' | 'destructive' | 'outline'> = {
  running: 'secondary',
  completed: 'success',
  failed: 'destructive',
};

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
  return `${scaled.toFixed(unit === 0 ? 0 : 1)} ${BYTE_UNITS[unit]}`;
}

export default function BackupsInventoryPanel() {
  const { toast } = useToast();
  const queryClient = useQueryClient();

  const [selectedBackup, setSelectedBackup] = useState<string | null>(null);
  const [importResult, setImportResult] = useState<BackupImportResult | null>(null);
  const [importError, setImportError] = useState<string | null>(null);

  const backupsQuery = useQuery({
    queryKey: ['admin', 'backups'],
    queryFn: opsApi.listBackups,
    refetchInterval: (query) =>
      (query.state.data ?? []).some((backup) => backup.status === 'running') ? 5000 : false,
    retry: false,
  });

  const detailQuery = useQuery({
    queryKey: ['admin', 'backup', selectedBackup],
    queryFn: () => opsApi.getBackup(selectedBackup as string),
    enabled: selectedBackup !== null,
    retry: false,
  });

  const importBackups = useMutation({
    mutationFn: opsApi.importBackups,
    onSuccess: (result) => {
      setImportError(null);
      setImportResult(result);
      toast({
        title: 'Backup import finished',
        description: `${result.imported.length} imported, ${result.skipped.length} skipped, ${result.rejected.length} rejected.`,
      });
      void queryClient.invalidateQueries({ queryKey: ['admin', 'backups'] });
    },
    onError: (error: Error) => {
      // 403 for a non-admin, 503 when the database is unavailable.
      setImportError(error.message);
    },
  });

  const backups = backupsQuery.data ?? [];
  const detail = detailQuery.data;

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          <div>
            <CardTitle>Backup inventory</CardTitle>
            <CardDescription>
              Every backup this node&apos;s database knows, across VMs and organizations. A restore is
              local to the node that holds the file.
            </CardDescription>
          </div>
          <Button onClick={() => importBackups.mutate()} disabled={importBackups.isPending}>
            {importBackups.isPending ? (
              <Loader2 className="mr-2 h-4 w-4 animate-spin" />
            ) : (
              <Upload className="mr-2 h-4 w-4" />
            )}
            Import backup files
          </Button>
        </CardHeader>
        <CardContent className="space-y-4">
          {importError ? (
            <Alert variant="destructive">
              <AlertTriangle className="h-4 w-4" />
              <AlertTitle>Import failed</AlertTitle>
              <AlertDescription>{importError}</AlertDescription>
            </Alert>
          ) : null}

          {importResult ? (
            <Alert>
              <AlertTitle>Import report</AlertTitle>
              <AlertDescription>
                <p>
                  Imported {importResult.imported.length}, skipped {importResult.skipped.length}, rejected{' '}
                  {importResult.rejected.length}.
                </p>
                {importResult.rejected.length > 0 ? (
                  <ul className="mt-2 list-disc pl-5 text-xs">
                    {importResult.rejected.map((entry) => (
                      <li key={entry.backup_id}>
                        {entry.backup_id}: {entry.reason || 'rejected'}
                      </li>
                    ))}
                  </ul>
                ) : null}
              </AlertDescription>
            </Alert>
          ) : null}

          {backupsQuery.isError ? (
            <Alert variant="destructive">
              <AlertTriangle className="h-4 w-4" />
              <AlertTitle>Backup inventory failed</AlertTitle>
              <AlertDescription>
                {backupsQuery.error instanceof Error
                  ? backupsQuery.error.message
                  : 'Failed to load backups.'}
              </AlertDescription>
            </Alert>
          ) : backups.length === 0 && !backupsQuery.isLoading ? (
            <p className="flex items-center text-sm text-muted-foreground">
              <DatabaseBackup className="mr-2 h-4 w-4" />
              No backups on this node yet. Create one from a VM&apos;s page, or import files whose
              sidecars survived a database reset.
            </p>
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>VM</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead>Size</TableHead>
                  <TableHead>Node</TableHead>
                  <TableHead>Created</TableHead>
                  <TableHead className="text-right">Actions</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {backups.map((backup) => (
                  <TableRow key={backup.id}>
                    <TableCell>
                      <div className="font-medium">{backup.vm_name}</div>
                      <div className="font-mono text-xs text-muted-foreground">{backup.vm_id}</div>
                    </TableCell>
                    <TableCell>
                      <Badge variant={BACKUP_STATUS_BADGE[backup.status] ?? 'outline'}>
                        {backup.status}
                      </Badge>
                    </TableCell>
                    <TableCell className="text-xs">{formatBytes(backup.size_bytes)}</TableCell>
                    <TableCell className="font-mono text-xs">{backup.node_id}</TableCell>
                    <TableCell className="text-xs">{new Date(backup.created_at).toLocaleString()}</TableCell>
                    <TableCell className="text-right">
                      <Button variant="outline" size="sm" onClick={() => setSelectedBackup(backup.id)}>
                        Details
                      </Button>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>

      <Dialog
        open={selectedBackup !== null}
        onOpenChange={(open) => (!open ? setSelectedBackup(null) : undefined)}
      >
        <DialogContent className="max-w-2xl">
          <DialogHeader>
            <DialogTitle>Backup {selectedBackup}</DialogTitle>
            <DialogDescription>
              The row the node stores, including the host path (an admin-only detail).
            </DialogDescription>
          </DialogHeader>
          {detailQuery.isError ? (
            <p className="text-sm text-destructive">
              {detailQuery.error instanceof Error ? detailQuery.error.message : 'Failed to load backup.'}
            </p>
          ) : detail ? (
            <dl className="grid grid-cols-1 gap-2 text-sm sm:grid-cols-2">
              <div>
                <dt className="text-muted-foreground">VM</dt>
                <dd>
                  {detail.vm_name} <span className="font-mono text-xs">{detail.vm_id}</span>
                </dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Status</dt>
                <dd>
                  <Badge variant={BACKUP_STATUS_BADGE[detail.status] ?? 'outline'}>{detail.status}</Badge>
                </dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Node</dt>
                <dd className="font-mono text-xs">{detail.node_id}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Size</dt>
                <dd>{formatBytes(detail.size_bytes)}</dd>
              </div>
              <div className="sm:col-span-2">
                <dt className="text-muted-foreground">SHA-256</dt>
                <dd className="break-all font-mono text-xs">{detail.sha256 || 'not computed'}</dd>
              </div>
              <div className="sm:col-span-2">
                <dt className="text-muted-foreground">Path</dt>
                <dd className="break-all font-mono text-xs">{detail.path || 'not shown'}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Created</dt>
                <dd>{new Date(detail.created_at).toLocaleString()}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Completed</dt>
                <dd>{detail.completed_at ? new Date(detail.completed_at).toLocaleString() : '—'}</dd>
              </div>
              {detail.error ? (
                <div className="sm:col-span-2">
                  <dt className="text-muted-foreground">Error</dt>
                  <dd className="text-destructive">{detail.error}</dd>
                </div>
              ) : null}
            </dl>
          ) : (
            <p className="flex items-center text-sm text-muted-foreground">
              <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              Loading backup…
            </p>
          )}
        </DialogContent>
      </Dialog>
    </div>
  );
}
