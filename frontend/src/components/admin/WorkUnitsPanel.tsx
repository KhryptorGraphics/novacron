'use client';

import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { AlertTriangle, Loader2, Play, RotateCcw } from 'lucide-react';

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { useToast } from '@/components/ui/use-toast';
import { opsApi, type WorkUnitDetail, type WorkUnitSubmission } from '@/lib/api/ops';

// A unit is live while any of these states is current; the panel polls only
// while something is live, like the fabric page does for jobs.
const ACTIVE_STATUSES: Record<string, boolean> = {
  pending: true,
  queued: true,
  running: true,
};

type TrackedUnit = {
  id: string;
  unit: WorkUnitDetail | null;
  error: string | null;
};

const STATUS_VARIANT: Record<string, 'default' | 'secondary' | 'success' | 'destructive' | 'outline'> = {
  running: 'default',
  queued: 'secondary',
  pending: 'secondary',
  completed: 'success',
  failed: 'destructive',
  cancelled: 'outline',
};

function splitList(value: string): string[] {
  return value
    .split(/[\s,]+/)
    .map((part) => part.trim())
    .filter(Boolean);
}

function parsePositiveInt(value: string): number | undefined {
  if (!value.trim()) {
    return undefined;
  }
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed > 0 ? Math.floor(parsed) : undefined;
}

function parsePositiveFloat(value: string): number | undefined {
  if (!value.trim()) {
    return undefined;
  }
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : undefined;
}

export default function WorkUnitsPanel() {
  const { toast } = useToast();
  const queryClient = useQueryClient();

  const [tracked, setTracked] = useState<string[]>([]);
  const [trackId, setTrackId] = useState('');
  const [name, setName] = useState('');
  const [command, setCommand] = useState('');
  const [args, setArgs] = useState('');
  const [artifactHashes, setArtifactHashes] = useState('');
  const [nodeId, setNodeId] = useState('');
  const [attemptLimit, setAttemptLimit] = useState('');
  const [limitMemoryMB, setLimitMemoryMB] = useState('');
  const [limitCPUs, setLimitCPUs] = useState('');
  const [limitPIDs, setLimitPIDs] = useState('');
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [logsFor, setLogsFor] = useState<string | null>(null);

  const unitsQuery = useQuery({
    queryKey: ['admin', 'work-units', tracked],
    queryFn: async (): Promise<TrackedUnit[]> => {
      return Promise.all(
        tracked.map(async (id): Promise<TrackedUnit> => {
          try {
            return { id, unit: await opsApi.getWorkUnit(id), error: null };
          } catch (error) {
            return {
              id,
              unit: null,
              error: error instanceof Error ? error.message : 'Failed to load this work unit.',
            };
          }
        }),
      );
    },
    enabled: tracked.length > 0,
    refetchInterval: (query) =>
      (query.state.data ?? []).some((row) => row.unit && ACTIVE_STATUSES[row.unit.status])
        ? 3000
        : false,
    retry: false,
  });

  const submit = useMutation({
    mutationFn: (body: WorkUnitSubmission) => opsApi.submitWorkUnit(body),
    onSuccess: (summary) => {
      setTracked((current) => (current.includes(summary.work_unit_id) ? current : [summary.work_unit_id, ...current]));
      setSubmitError(null);
      setCommand('');
      setArgs('');
      toast({
        title: 'Work unit submitted',
        description: `${summary.work_unit_id} is ${summary.status} on ${summary.node_id || 'the placed node'}.`,
      });
      void queryClient.invalidateQueries({ queryKey: ['admin', 'work-units'] });
    },
    onError: (error: Error) => {
      // 400 (trusted-operator marker missing), 403 (not an admin) and 503 (no
      // node fits) all answer with the server's message.
      setSubmitError(error.message);
    },
  });

  const retry = useMutation({
    mutationFn: (workUnitId: string) => opsApi.retryWorkUnit(workUnitId),
    onSuccess: (result) => {
      setActionError(null);
      toast({ title: 'Retry started', description: `${result.work_unit_id} is ${result.status}.` });
      void queryClient.invalidateQueries({ queryKey: ['admin', 'work-units'] });
    },
    onError: (error: Error) => {
      // 409 when attempts are exhausted or the unit is still running.
      setActionError(error.message);
    },
  });

  const handleSubmit = () => {
    const body: WorkUnitSubmission = {
      command: command.trim(),
      artifact_hashes: splitList(artifactHashes),
    };
    if (name.trim()) {
      body.name = name.trim();
    }
    const parsedArgs = splitList(args);
    if (parsedArgs.length > 0) {
      body.args = parsedArgs;
    }
    if (nodeId.trim()) {
      body.node_id = nodeId.trim();
    }
    const parsedAttempts = parsePositiveInt(attemptLimit);
    if (parsedAttempts !== undefined) {
      body.attempt_limit = parsedAttempts;
    }
    const limits: NonNullable<WorkUnitSubmission['limits']> = {};
    const memory = parsePositiveInt(limitMemoryMB);
    const cpus = parsePositiveFloat(limitCPUs);
    const pids = parsePositiveInt(limitPIDs);
    if (memory !== undefined) {
      limits.memory_mb = memory;
    }
    if (cpus !== undefined) {
      limits.cpus = cpus;
    }
    if (pids !== undefined) {
      limits.pids = pids;
    }
    if (Object.keys(limits).length > 0) {
      body.limits = limits;
    }
    submit.mutate(body);
  };

  const rows = unitsQuery.data ?? [];
  const logsUnit = logsFor ? rows.find((row) => row.id === logsFor)?.unit ?? null : null;

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <CardTitle>Submit a work unit</CardTitle>
          <CardDescription>
            Content-addressed inputs with checkpoint/retry. The command runs as a native process on the
            placed node; the route is admin-only and requires the trusted-operator opt-in marker, which
            this form sends.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {submitError ? (
            <Alert variant="destructive">
              <AlertTriangle className="h-4 w-4" />
              <AlertTitle>Work unit was not accepted</AlertTitle>
              <AlertDescription>{submitError}</AlertDescription>
            </Alert>
          ) : null}

          <div className="grid gap-4 md:grid-cols-2">
            <div className="space-y-2">
              <Label htmlFor="work-unit-name">Name (optional)</Label>
              <Input
                id="work-unit-name"
                value={name}
                onChange={(event) => setName(event.target.value)}
                placeholder="nightly-index"
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="work-unit-node">Node (optional)</Label>
              <Input
                id="work-unit-node"
                value={nodeId}
                onChange={(event) => setNodeId(event.target.value)}
                placeholder="leave empty to let placement decide"
              />
            </div>
            <div className="space-y-2 md:col-span-2">
              <Label htmlFor="work-unit-command">Command</Label>
              <Input
                id="work-unit-command"
                value={command}
                onChange={(event) => setCommand(event.target.value)}
                placeholder="/usr/bin/python3"
                required
              />
            </div>
            <div className="space-y-2 md:col-span-2">
              <Label htmlFor="work-unit-args">Arguments (space or comma separated, optional)</Label>
              <Input
                id="work-unit-args"
                value={args}
                onChange={(event) => setArgs(event.target.value)}
                placeholder="/inputs/index.py --limit 100"
              />
            </div>
            <div className="space-y-2 md:col-span-2">
              <Label htmlFor="work-unit-artifacts">Artifact SHA-256 hashes (required)</Label>
              <Input
                id="work-unit-artifacts"
                value={artifactHashes}
                onChange={(event) => setArtifactHashes(event.target.value)}
                placeholder="stored by POST /api/compute/work-units/artifacts"
                required
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="work-unit-attempts">Attempt limit (optional)</Label>
              <Input
                id="work-unit-attempts"
                type="number"
                min={1}
                value={attemptLimit}
                onChange={(event) => setAttemptLimit(event.target.value)}
                placeholder="10"
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="work-unit-limit-memory">Memory limit (MiB, optional)</Label>
              <Input
                id="work-unit-limit-memory"
                type="number"
                min={1}
                value={limitMemoryMB}
                onChange={(event) => setLimitMemoryMB(event.target.value)}
                placeholder="node default"
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="work-unit-limit-cpus">CPU limit (optional)</Label>
              <Input
                id="work-unit-limit-cpus"
                type="number"
                min={0.1}
                step={0.1}
                value={limitCPUs}
                onChange={(event) => setLimitCPUs(event.target.value)}
                placeholder="node default"
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="work-unit-limit-pids">Process limit (optional)</Label>
              <Input
                id="work-unit-limit-pids"
                type="number"
                min={1}
                value={limitPIDs}
                onChange={(event) => setLimitPIDs(event.target.value)}
                placeholder="node default"
              />
            </div>
          </div>

          <Button onClick={handleSubmit} disabled={submit.isPending || !command.trim() || !artifactHashes.trim()}>
            {submit.isPending ? (
              <Loader2 className="mr-2 h-4 w-4 animate-spin" />
            ) : (
              <Play className="mr-2 h-4 w-4" />
            )}
            Submit work unit
          </Button>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Tracked work units</CardTitle>
          <CardDescription>
            Units submitted from this page in this session, plus any existing unit id you track. The
            console has no list route, so a unit is looked up by id.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-col gap-2 sm:flex-row">
            <Input
              aria-label="Track work unit id"
              value={trackId}
              onChange={(event) => setTrackId(event.target.value)}
              placeholder="work unit id"
            />
            <Button
              variant="outline"
              onClick={() => {
                const id = trackId.trim();
                if (!id) {
                  return;
                }
                setTracked((current) => (current.includes(id) ? current : [id, ...current]));
                setTrackId('');
              }}
            >
              Track
            </Button>
          </div>

          {actionError ? (
            <Alert variant="destructive">
              <AlertTriangle className="h-4 w-4" />
              <AlertTitle>Retry failed</AlertTitle>
              <AlertDescription>{actionError}</AlertDescription>
            </Alert>
          ) : null}

          {tracked.length === 0 ? (
            <p className="text-sm text-muted-foreground">
              Nothing tracked yet. Submit a work unit above and its status and log tails appear here.
            </p>
          ) : unitsQuery.isError ? (
            <p className="text-sm text-destructive">
              {unitsQuery.error instanceof Error ? unitsQuery.error.message : 'Failed to load work units.'}
            </p>
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Work unit</TableHead>
                  <TableHead>Command</TableHead>
                  <TableHead>Node</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead>Attempts</TableHead>
                  <TableHead>Checkpoint</TableHead>
                  <TableHead className="text-right">Actions</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {rows.map((row) => {
                  const unit = row.unit;
                  const canRetry =
                    !!unit && unit.status === 'failed' && unit.attempts < unit.attempt_limit;
                  return (
                    <TableRow key={row.id}>
                      <TableCell className="font-mono text-xs">{row.id}</TableCell>
                      <TableCell className="max-w-[16rem] truncate font-mono text-xs">
                        {unit?.command ?? '—'}
                      </TableCell>
                      <TableCell className="text-xs">{unit?.node_id || '—'}</TableCell>
                      <TableCell>
                        {unit ? (
                          <Badge variant={STATUS_VARIANT[unit.status] ?? 'outline'}>{unit.status}</Badge>
                        ) : (
                          <span className="text-xs text-destructive">{row.error}</span>
                        )}
                      </TableCell>
                      <TableCell className="text-xs">
                        {unit ? `${unit.attempts}/${unit.attempt_limit}` : '—'}
                      </TableCell>
                      <TableCell className="text-xs">
                        {unit
                          ? unit.checkpoint.available
                            ? `${unit.checkpoint.size_bytes} bytes`
                            : unit.checkpoint_state || 'none'
                          : '—'}
                      </TableCell>
                      <TableCell className="text-right">
                        <div className="flex justify-end gap-2">
                          <Button
                            variant="outline"
                            size="sm"
                            onClick={() => setLogsFor(row.id)}
                            disabled={!unit}
                          >
                            Logs
                          </Button>
                          <Button
                            variant="outline"
                            size="sm"
                            onClick={() => retry.mutate(row.id)}
                            disabled={!canRetry || retry.isPending}
                          >
                            <RotateCcw className="mr-1 h-3 w-3" />
                            Retry
                          </Button>
                        </div>
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>

      <Dialog open={logsFor !== null} onOpenChange={(open) => (!open ? setLogsFor(null) : undefined)}>
        <DialogContent className="max-w-3xl">
          <DialogHeader>
            <DialogTitle>Work unit {logsFor}</DialogTitle>
            <DialogDescription>
              Status, checkpoint and the stdout/stderr tails the executing node reports.
            </DialogDescription>
          </DialogHeader>
          {logsUnit ? (
            <div className="space-y-3 text-sm">
              <div className="flex flex-wrap gap-3">
                <Badge variant={STATUS_VARIANT[logsUnit.status] ?? 'outline'}>{logsUnit.status}</Badge>
                <span className="text-muted-foreground">Attempts {logsUnit.attempts}/{logsUnit.attempt_limit}</span>
                <span className="text-muted-foreground">Checkpoint: {logsUnit.checkpoint_state || 'none'}</span>
              </div>
              {logsUnit.error ? <p className="text-destructive">{logsUnit.error}</p> : null}
              {logsUnit.exit_reason ? (
                <p className="text-destructive">Exit reason: {logsUnit.exit_reason}</p>
              ) : null}
              {logsUnit.logs_error ? <p className="text-destructive">{logsUnit.logs_error}</p> : null}
              <div className="space-y-1">
                <p className="font-medium">stdout</p>
                <pre className="max-h-48 overflow-auto rounded bg-muted p-2 text-xs">
                  {logsUnit.logs?.stdout || 'No stdout captured yet.'}
                </pre>
              </div>
              <div className="space-y-1">
                <p className="font-medium">stderr</p>
                <pre className="max-h-48 overflow-auto rounded bg-muted p-2 text-xs">
                  {logsUnit.logs?.stderr || 'No stderr captured yet.'}
                </pre>
              </div>
            </div>
          ) : (
            <p className="text-sm text-muted-foreground">Loading work unit…</p>
          )}
        </DialogContent>
      </Dialog>
    </div>
  );
}
