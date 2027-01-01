'use client';

import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowLeftRight,
  CheckCircle2,
  Cpu,
  HeartPulse,
  Loader2,
  Plus,
  RefreshCw,
  ScrollText,
  ShieldCheck,
  Sparkles,
  Trash2,
  XCircle,
} from 'lucide-react';

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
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
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Skeleton } from '@/components/ui/skeleton';
import { Switch } from '@/components/ui/switch';
import {
  Table,
  TableBody,
  TableCaption,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Textarea } from '@/components/ui/textarea';
import {
  durationToSeconds,
  orchestrationApi,
  secondsToDuration,
  type AutoScalerStatus,
  type AutoScalerTarget,
  type EngineStatus,
  type HealingControllerStatus,
  type HealingDecision,
  type HealingTarget,
  type HealthStatus,
  type OrchestrationPolicy,
  type PlacementDecision,
  type PolicyEvaluationContext,
  type PolicyEvaluationResult,
  type PolicyListFilter,
  type PolicyValidationResult,
  type ResourcePrediction,
  type ScalingDecision,
} from '@/lib/api/orchestration';
import { isAdminRole, useRole } from '@/lib/roles';

// Role checks only decide what this panel shows; every orchestration route is
// enforced admin-or-super-admin by the server (registerOrchestrationRoutes).
const checkAdmin = () => isAdminRole();

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

// Go zero times encode as 0001-01-01T00:00:00Z; render those as "never".
function formatTimestamp(value: string | null | undefined): string {
  if (!value || value.startsWith('0001-01-01')) {
    return '—';
  }
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) {
    return value;
  }
  return parsed.toLocaleString();
}

function formatDuration(nanoseconds: number | null | undefined): string {
  if (typeof nanoseconds !== 'number' || !Number.isFinite(nanoseconds) || nanoseconds <= 0) {
    return '—';
  }
  const seconds = durationToSeconds(nanoseconds);
  if (seconds < 60) {
    return `${Math.round(seconds)}s`;
  }
  if (seconds < 3600) {
    return `${Math.round(seconds / 60)}m`;
  }
  if (seconds < 86400) {
    return `${(seconds / 3600).toFixed(1)}h`;
  }
  return `${(seconds / 86400).toFixed(1)}d`;
}

function formatPercent(value: number | null | undefined, digits = 0): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return '—';
  }
  return `${(value * 100).toFixed(digits)}%`;
}

function formatDecimal(value: number | null | undefined, digits = 3): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return '—';
  }
  return value.toFixed(digits);
}

function parseNumber(value: string, fallback: number): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function parseInteger(value: string, fallback: number): number {
  const parsed = Number.parseInt(value, 10);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function EnabledBadge({ enabled }: { enabled: boolean }) {
  return (
    <Badge variant={enabled ? 'success' : 'secondary'}>{enabled ? 'enabled' : 'disabled'}</Badge>
  );
}

function ErrorAlert({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <Alert variant="destructive">
      <AlertTriangle className="h-4 w-4" />
      <AlertTitle>Request failed</AlertTitle>
      <AlertDescription className="flex items-start justify-between gap-4">
        <span className="break-words">{message}</span>
        {onRetry ? (
          <Button variant="outline" size="sm" onClick={onRetry}>
            <RefreshCw className="mr-1 h-3 w-3" aria-hidden="true" />
            Retry
          </Button>
        ) : null}
      </AlertDescription>
    </Alert>
  );
}

function EmptyState({
  icon,
  title,
  description,
  action,
}: {
  icon: React.ReactNode;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center gap-2 rounded-lg border border-dashed p-8 text-center">
      <div className="text-muted-foreground">{icon}</div>
      <p className="font-medium">{title}</p>
      <p className="max-w-prose text-sm text-muted-foreground">{description}</p>
      {action}
    </div>
  );
}

function KeyValueTable({ data, caption }: { data: Record<string, unknown>; caption: string }) {
  const entries = Object.entries(data);
  if (entries.length === 0) {
    return <p className="text-sm text-muted-foreground">No {caption.toLowerCase()} reported.</p>;
  }
  return (
    <Table>
      <TableCaption className="sr-only">{caption}</TableCaption>
      <TableHeader>
        <TableRow>
          <TableHead>Key</TableHead>
          <TableHead>Value</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {entries.map(([key, value]) => (
          <TableRow key={key}>
            <TableCell className="font-mono text-xs">{key}</TableCell>
            <TableCell className="break-all font-mono text-xs">
              {typeof value === 'string' ? value : JSON.stringify(value)}
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

function JsonBlock({ value }: { value: unknown }) {
  return (
    <pre className="max-h-64 overflow-auto rounded-md bg-muted p-3 text-xs">
      {JSON.stringify(value, null, 2)}
    </pre>
  );
}

function ConfirmDialog({
  open,
  title,
  description,
  confirmLabel,
  busyLabel,
  onCancel,
  onConfirm,
}: {
  open: boolean;
  title: string;
  description: string;
  confirmLabel: string;
  busyLabel: string;
  onCancel: () => void;
  onConfirm: () => Promise<void>;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) {
      setBusy(false);
      setError(null);
    }
  }, [open]);

  const confirm = async () => {
    setBusy(true);
    setError(null);
    try {
      await onConfirm();
    } catch (confirmError) {
      setError(errorText(confirmError));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={(next) => (next ? undefined : onCancel())}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
          <DialogDescription>{description}</DialogDescription>
        </DialogHeader>
        {error ? <ErrorAlert message={error} /> : null}
        <DialogFooter>
          <Button variant="outline" onClick={onCancel} disabled={busy}>
            Cancel
          </Button>
          <Button variant="destructive" onClick={confirm} disabled={busy}>
            {busy ? (
              <>
                <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" />
                {busyLabel}
              </>
            ) : (
              confirmLabel
            )}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

// ---------------------------------------------------------------------------
// Overview

function OverviewSection({ onNavigate }: { onNavigate: (section: string) => void }) {
  const [engine, setEngine] = useState<EngineStatus | null>(null);
  const [autoscaling, setAutoscaling] = useState<AutoScalerStatus | null>(null);
  const [healing, setHealing] = useState<HealingControllerStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [errors, setErrors] = useState<string[]>([]);

  const load = useCallback(async () => {
    setLoading(true);
    const [engineResult, autoscalingResult, healingResult] = await Promise.allSettled([
      orchestrationApi.getStatus(),
      orchestrationApi.autoscaling.getStatus(),
      orchestrationApi.healing.getStatus(),
    ]);

    const failures: string[] = [];
    setEngine(engineResult.status === 'fulfilled' ? engineResult.value : null);
    if (engineResult.status === 'rejected') {
      failures.push(`Orchestration engine status: ${errorText(engineResult.reason)}`);
    }
    setAutoscaling(autoscalingResult.status === 'fulfilled' ? autoscalingResult.value : null);
    if (autoscalingResult.status === 'rejected') {
      failures.push(`Autoscaling status: ${errorText(autoscalingResult.reason)}`);
    }
    setHealing(healingResult.status === 'fulfilled' ? healingResult.value : null);
    if (healingResult.status === 'rejected') {
      failures.push(`Healing status: ${errorText(healingResult.reason)}`);
    }
    setErrors(failures);
    setLoading(false);
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  if (loading && !engine && !autoscaling && !healing) {
    return <Skeleton className="h-48 w-full" />;
  }

  return (
    <div className="space-y-4">
      {errors.length > 0 ? (
        <div className="space-y-2">
          {errors.map((message) => (
            <ErrorAlert key={message} message={message} onRetry={() => void load()} />
          ))}
        </div>
      ) : null}

      <div className="grid gap-4 lg:grid-cols-3">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <Activity className="h-4 w-4" aria-hidden="true" />
              Orchestration engine
            </CardTitle>
            <CardDescription>The event loop that drives policies and decisions.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            {engine ? (
              <>
                <div className="flex items-center gap-2">
                  <Badge variant={engine.state === 'running' ? 'success' : 'warning'}>
                    {engine.state}
                  </Badge>
                  <span className="text-sm text-muted-foreground">
                    started {formatTimestamp(engine.start_time)}
                  </span>
                </div>
                <dl className="grid grid-cols-2 gap-2 text-sm">
                  <div>
                    <dt className="text-muted-foreground">Active policies</dt>
                    <dd className="font-medium">{engine.active_policies}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Events processed</dt>
                    <dd className="font-medium">{engine.events_processed}</dd>
                  </div>
                </dl>
                <KeyValueTable data={engine.metrics ?? {}} caption="Engine metrics" />
              </>
            ) : (
              <p className="text-sm text-muted-foreground">Engine status unavailable.</p>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <Cpu className="h-4 w-4" aria-hidden="true" />
              Autoscaler
            </CardTitle>
            <CardDescription>
              Scaling recommendations from a linear trend of host usage. Nothing is scaled.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            {autoscaling ? (
              <>
                <div className="flex items-center gap-2">
                  <Badge variant={autoscaling.running ? 'success' : 'secondary'}>
                    {autoscaling.running ? 'running' : 'stopped'}
                  </Badge>
                  <span className="text-sm text-muted-foreground">
                    uptime {formatDuration(autoscaling.uptime)}
                  </span>
                </div>
                <dl className="grid grid-cols-2 gap-2 text-sm">
                  <div>
                    <dt className="text-muted-foreground">Targets</dt>
                    <dd className="font-medium">{autoscaling.targets_count}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Decisions</dt>
                    <dd className="font-medium">{autoscaling.decisions_count}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Predictions</dt>
                    <dd className="font-medium">{autoscaling.predictions_count}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Last decision</dt>
                    <dd className="font-medium">{formatTimestamp(autoscaling.last_decision_time)}</dd>
                  </div>
                </dl>
                <p className="text-xs text-muted-foreground">
                  {autoscaling.model_info?.data_points
                    ? `Model ${autoscaling.model_info.model_type} over ${autoscaling.model_info.data_points} samples · fit ${formatPercent(autoscaling.model_info.accuracy, 1)}`
                    : 'Model not trained yet: it needs 10 samples over 5 minutes.'}
                </p>
              </>
            ) : (
              <p className="text-sm text-muted-foreground">Autoscaling status unavailable.</p>
            )}
            <Button variant="outline" size="sm" onClick={() => onNavigate('autoscaling')}>
              Open autoscaling
            </Button>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <HeartPulse className="h-4 w-4" aria-hidden="true" />
              Healing controller
            </CardTitle>
            <CardDescription>Health checks and recovery attempts.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            {healing ? (
              <>
                <div className="flex items-center gap-2">
                  <Badge variant={healing.running ? 'success' : 'secondary'}>
                    {healing.running ? 'running' : 'stopped'}
                  </Badge>
                  <span className="text-sm text-muted-foreground">
                    every {formatDuration(healing.monitoring_interval)}
                  </span>
                </div>
                <dl className="grid grid-cols-2 gap-2 text-sm">
                  <div>
                    <dt className="text-muted-foreground">Targets</dt>
                    <dd className="font-medium">{healing.targets_count}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Active healings</dt>
                    <dd className="font-medium">{healing.active_healings}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Attempts</dt>
                    <dd className="font-medium">{healing.healing_attempts}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Success rate</dt>
                    {/* success_rate is already 0 to 100 */}
                    <dd className="font-medium">{formatPercent(healing.success_rate / 100, 1)}</dd>
                  </div>
                </dl>
              </>
            ) : (
              <p className="text-sm text-muted-foreground">Healing status unavailable.</p>
            )}
            <Button variant="outline" size="sm" onClick={() => onNavigate('healing')}>
              Open healing
            </Button>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Autoscaling

const AUTOSCALING_TYPES = ['vm', 'node', 'cluster'];

type AutoScalingFormState = {
  id: string;
  type: string;
  enabled: boolean;
  cpuUp: string;
  cpuDown: string;
  memUp: string;
  memDown: string;
  minReplicas: string;
  maxReplicas: string;
  cooldownSeconds: string;
  predictionWeight: string;
};

// Utilisation fractions (0 to 1), the unit the autoscaler compares metrics in.
const DEFAULT_THRESHOLDS = { cpuUp: 0.8, cpuDown: 0.2, memUp: 0.85, memDown: 0.3 };

const EMPTY_AUTOSCALING_FORM: AutoScalingFormState = {
  id: '',
  type: 'vm',
  enabled: true,
  cpuUp: String(DEFAULT_THRESHOLDS.cpuUp),
  cpuDown: String(DEFAULT_THRESHOLDS.cpuDown),
  memUp: String(DEFAULT_THRESHOLDS.memUp),
  memDown: String(DEFAULT_THRESHOLDS.memDown),
  minReplicas: '1',
  maxReplicas: '10',
  cooldownSeconds: '300',
  predictionWeight: '0.5',
};

function targetToForm(target: AutoScalerTarget): AutoScalingFormState {
  const thresholds = target.thresholds;
  return {
    id: target.id,
    type: target.type,
    enabled: target.enabled,
    cpuUp: String(thresholds?.cpu_scale_up_threshold ?? DEFAULT_THRESHOLDS.cpuUp),
    cpuDown: String(thresholds?.cpu_scale_down_threshold ?? DEFAULT_THRESHOLDS.cpuDown),
    memUp: String(thresholds?.memory_scale_up_threshold ?? DEFAULT_THRESHOLDS.memUp),
    memDown: String(thresholds?.memory_scale_down_threshold ?? DEFAULT_THRESHOLDS.memDown),
    minReplicas: String(thresholds?.min_replicas ?? 1),
    maxReplicas: String(thresholds?.max_replicas ?? 10),
    cooldownSeconds: String(Math.round(durationToSeconds(thresholds?.cooldown_period ?? 0)) || 300),
    predictionWeight: String(thresholds?.prediction_weight ?? 0.5),
  };
}

function formToTarget(form: AutoScalingFormState): AutoScalerTarget {
  const id = form.id.trim();
  if (!id) {
    throw new Error('Target id is required.');
  }
  const now = new Date().toISOString();
  return {
    id,
    type: form.type,
    enabled: form.enabled,
    thresholds: {
      cpu_scale_up_threshold: parseNumber(form.cpuUp, DEFAULT_THRESHOLDS.cpuUp),
      cpu_scale_down_threshold: parseNumber(form.cpuDown, DEFAULT_THRESHOLDS.cpuDown),
      memory_scale_up_threshold: parseNumber(form.memUp, DEFAULT_THRESHOLDS.memUp),
      memory_scale_down_threshold: parseNumber(form.memDown, DEFAULT_THRESHOLDS.memDown),
      min_replicas: parseInteger(form.minReplicas, 1),
      max_replicas: parseInteger(form.maxReplicas, 10),
      cooldown_period: secondsToDuration(parseNumber(form.cooldownSeconds, 300)),
      scale_up_stabilization: 0,
      scale_down_stabilization: 0,
      prediction_weight: parseNumber(form.predictionWeight, 0.5),
    },
    created_at: now,
    updated_at: now,
  };
}

function AutoScalingTargetDialog({
  open,
  targetId,
  onClose,
  onSaved,
}: {
  open: boolean;
  targetId: string | null;
  onClose: () => void;
  onSaved: () => void;
}) {
  const [form, setForm] = useState<AutoScalingFormState>(EMPTY_AUTOSCALING_FORM);
  const [loaded, setLoaded] = useState<AutoScalerTarget | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) {
      return undefined;
    }
    setSaveError(null);
    if (!targetId) {
      setLoaded(null);
      setLoadError(null);
      setForm(EMPTY_AUTOSCALING_FORM);
      return undefined;
    }
    let cancelled = false;
    setLoading(true);
    setLoadError(null);
    orchestrationApi.autoscaling
      .getTarget(targetId)
      .then((target) => {
        if (cancelled) {
          return;
        }
        setLoaded(target);
        setForm(targetToForm(target));
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          setLoadError(errorText(error));
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [open, targetId]);

  const update = <K extends keyof AutoScalingFormState>(key: K, value: AutoScalingFormState[K]) => {
    setForm((current) => ({ ...current, [key]: value }));
  };

  const submit = async () => {
    setSaving(true);
    setSaveError(null);
    try {
      const target = formToTarget({ ...form, id: targetId ?? form.id });
      if (targetId) {
        await orchestrationApi.autoscaling.updateTarget(targetId, {
          ...target,
          ...(loaded ? { created_at: loaded.created_at } : {}),
        });
      } else {
        await orchestrationApi.autoscaling.createTarget(target);
      }
      onSaved();
    } catch (error) {
      setSaveError(errorText(error));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={(next) => (next ? undefined : onClose())}>
      <DialogContent className="max-h-[90vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>{targetId ? 'Edit autoscaling target' : 'New autoscaling target'}</DialogTitle>
          <DialogDescription>
            CPU and memory thresholds are utilisation fractions from 0 to 1 (0.8 is 80%). The
            cooldown is entered in seconds. Replica bounds apply only when a replica count is
            measured, and this server measures none.
          </DialogDescription>
        </DialogHeader>

        {loadError ? <ErrorAlert message={loadError} /> : null}
        {loading ? <Skeleton className="h-40 w-full" /> : null}

        {!loading ? (
          <div className="grid gap-4">
            <div className="grid gap-2">
              <Label htmlFor="autoscaling-target-id">Target id</Label>
              <Input
                id="autoscaling-target-id"
                value={form.id}
                disabled={Boolean(targetId)}
                onChange={(event) => update('id', event.target.value)}
                placeholder="vm-id, node id or cluster id"
              />
            </div>
            <div className="grid gap-2">
              <Label htmlFor="autoscaling-target-type">Target type</Label>
              <Select value={form.type} onValueChange={(value) => update('type', value)}>
                <SelectTrigger id="autoscaling-target-type" aria-label="Target type">
                  <SelectValue placeholder="Select a type" />
                </SelectTrigger>
                <SelectContent>
                  {AUTOSCALING_TYPES.map((type) => (
                    <SelectItem key={type} value={type}>
                      {type}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="flex items-center justify-between rounded-md border p-3">
              <div>
                <Label htmlFor="autoscaling-target-enabled">Enabled</Label>
                <p className="text-xs text-muted-foreground">
                  Disabled targets are stored but never evaluated.
                </p>
              </div>
              <Switch
                id="autoscaling-target-enabled"
                checked={form.enabled}
                onCheckedChange={(checked) => update('enabled', checked)}
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="grid gap-2">
                <Label htmlFor="autoscaling-cpu-up">CPU scale-up threshold</Label>
                <Input
                  id="autoscaling-cpu-up"
                  type="number"
                  step="0.01"
                  min="0"
                  max="1"
                  value={form.cpuUp}
                  onChange={(event) => update('cpuUp', event.target.value)}
                />
              </div>
              <div className="grid gap-2">
                <Label htmlFor="autoscaling-cpu-down">CPU scale-down threshold</Label>
                <Input
                  id="autoscaling-cpu-down"
                  type="number"
                  step="0.01"
                  min="0"
                  max="1"
                  value={form.cpuDown}
                  onChange={(event) => update('cpuDown', event.target.value)}
                />
              </div>
              <div className="grid gap-2">
                <Label htmlFor="autoscaling-mem-up">Memory scale-up threshold</Label>
                <Input
                  id="autoscaling-mem-up"
                  type="number"
                  step="0.01"
                  min="0"
                  max="1"
                  value={form.memUp}
                  onChange={(event) => update('memUp', event.target.value)}
                />
              </div>
              <div className="grid gap-2">
                <Label htmlFor="autoscaling-mem-down">Memory scale-down threshold</Label>
                <Input
                  id="autoscaling-mem-down"
                  type="number"
                  step="0.01"
                  min="0"
                  max="1"
                  value={form.memDown}
                  onChange={(event) => update('memDown', event.target.value)}
                />
              </div>
              <div className="grid gap-2">
                <Label htmlFor="autoscaling-min">Min replicas</Label>
                <Input
                  id="autoscaling-min"
                  type="number"
                  min="0"
                  value={form.minReplicas}
                  onChange={(event) => update('minReplicas', event.target.value)}
                />
              </div>
              <div className="grid gap-2">
                <Label htmlFor="autoscaling-max">Max replicas</Label>
                <Input
                  id="autoscaling-max"
                  type="number"
                  min="1"
                  value={form.maxReplicas}
                  onChange={(event) => update('maxReplicas', event.target.value)}
                />
              </div>
              <div className="grid gap-2">
                <Label htmlFor="autoscaling-cooldown">Cooldown (seconds)</Label>
                <Input
                  id="autoscaling-cooldown"
                  type="number"
                  min="0"
                  value={form.cooldownSeconds}
                  onChange={(event) => update('cooldownSeconds', event.target.value)}
                />
              </div>
              <div className="grid gap-2">
                <Label htmlFor="autoscaling-weight">Prediction weight</Label>
                <Input
                  id="autoscaling-weight"
                  type="number"
                  step="0.05"
                  min="0"
                  max="1"
                  value={form.predictionWeight}
                  onChange={(event) => update('predictionWeight', event.target.value)}
                />
              </div>
            </div>

            {saveError ? <ErrorAlert message={saveError} /> : null}
          </div>
        ) : null}

        <DialogFooter>
          <Button variant="outline" onClick={onClose} disabled={saving}>
            Cancel
          </Button>
          <Button onClick={submit} disabled={saving || loading || Boolean(loadError)}>
            {saving ? <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" /> : null}
            {targetId ? 'Save target' : 'Create target'}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function ScalingDecisionDialog({
  targetId,
  onClose,
}: {
  targetId: string | null;
  onClose: () => void;
}) {
  const [decision, setDecision] = useState<ScalingDecision | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!targetId) {
      return undefined;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    setDecision(null);
    orchestrationApi.autoscaling
      .getDecision(targetId)
      .then((result) => {
        if (!cancelled) {
          setDecision(result);
        }
      })
      .catch((loadError: unknown) => {
        if (!cancelled) {
          setError(errorText(loadError));
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [targetId]);

  return (
    <Dialog open={Boolean(targetId)} onOpenChange={(next) => (next ? undefined : onClose())}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Scaling recommendation for {targetId}</DialogTitle>
          <DialogDescription>
            Computed now from the usage of the host the autoscaler runs on. Nothing is scaled: there
            is no actuator.
          </DialogDescription>
        </DialogHeader>
        {loading ? <Skeleton className="h-32 w-full" /> : null}
        {error ? <ErrorAlert message={error} /> : null}
        {decision ? (
          <div className="space-y-3">
            <div className="flex items-center gap-2">
              <Badge
                variant={
                  decision.action === 'scale_up'
                    ? 'warning'
                    : decision.action === 'scale_down'
                      ? 'secondary'
                      : 'outline'
                }
              >
                {decision.action}
              </Badge>
              <span className="text-sm">
                {decision.current_scale
                  ? `recommended replicas: ${decision.current_scale} to ${decision.target_scale}`
                  : 'direction only: the replica count is not measured'}
              </span>
            </div>
            <p className="text-sm">{decision.reason}</p>
            <dl className="grid grid-cols-2 gap-2 text-sm">
              <div>
                <dt className="text-muted-foreground">Confidence</dt>
                <dd>{formatPercent(decision.confidence, 1)}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Decided</dt>
                <dd>{formatTimestamp(decision.decision_time)}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Cooldown until</dt>
                <dd>{formatTimestamp(decision.cooldown_until)}</dd>
              </div>
            </dl>
            {decision.metadata ? <JsonBlock value={decision.metadata} /> : null}
          </div>
        ) : null}
        <DialogFooter>
          <Button variant="outline" onClick={onClose}>
            Close
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function PredictionDialog({ targetId, onClose }: { targetId: string | null; onClose: () => void }) {
  const [horizon, setHorizon] = useState('30');
  const [prediction, setPrediction] = useState<ResourcePrediction | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const load = useCallback(
    async (id: string, horizonMinutes: number) => {
      setLoading(true);
      setError(null);
      setPrediction(null);
      try {
        setPrediction(await orchestrationApi.autoscaling.getPrediction(id, horizonMinutes));
      } catch (loadError) {
        setError(errorText(loadError));
      } finally {
        setLoading(false);
      }
    },
    [],
  );

  useEffect(() => {
    if (!targetId) {
      return;
    }
    void load(targetId, parseInteger(horizon, 30));
    // The horizon is applied by the Predict button; opening always uses 30.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [targetId, load]);

  return (
    <Dialog open={Boolean(targetId)} onOpenChange={(next) => (next ? undefined : onClose())}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Prediction for {targetId}</DialogTitle>
          <DialogDescription>
            A linear trend of the CPU and memory use of the host the autoscaler runs on, extended over
            the horizon. It needs 10 samples over 5 minutes.
          </DialogDescription>
        </DialogHeader>
        <div className="flex items-end gap-2">
          <div className="grid flex-1 gap-2">
            <Label htmlFor="prediction-horizon">Horizon (minutes)</Label>
            <Input
              id="prediction-horizon"
              type="number"
              min="1"
              value={horizon}
              onChange={(event) => setHorizon(event.target.value)}
            />
          </div>
          <Button
            variant="outline"
            onClick={() => targetId && void load(targetId, parseInteger(horizon, 30))}
            disabled={loading}
          >
            Predict
          </Button>
        </div>
        {loading ? <Skeleton className="h-32 w-full" /> : null}
        {error ? <ErrorAlert message={error} /> : null}
        {prediction ? (
          <div className="space-y-3">
            <div className="flex items-center gap-2">
              <Badge variant="outline">{prediction.trend_direction}</Badge>
              <span className="text-sm text-muted-foreground">
                {prediction.horizon_minutes} minute horizon
              </span>
            </div>
            <dl className="grid grid-cols-2 gap-2 text-sm">
              <div>
                <dt className="text-muted-foreground">Predicted CPU</dt>
                <dd>{formatPercent(prediction.predicted_cpu, 1)}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Predicted memory</dt>
                <dd>{formatPercent(prediction.predicted_memory, 1)}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Confidence</dt>
                <dd>{formatPercent(prediction.confidence, 1)}</dd>
              </div>
            </dl>
            {prediction.metadata ? <JsonBlock value={prediction.metadata} /> : null}
          </div>
        ) : null}
        <DialogFooter>
          <Button variant="outline" onClick={onClose}>
            Close
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function AutoscalingSection() {
  const [status, setStatus] = useState<AutoScalerStatus | null>(null);
  const [targets, setTargets] = useState<AutoScalerTarget[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [editorTargetId, setEditorTargetId] = useState<string | null>(null);
  const [editorOpen, setEditorOpen] = useState(false);
  const [decisionTargetId, setDecisionTargetId] = useState<string | null>(null);
  const [predictionTargetId, setPredictionTargetId] = useState<string | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<AutoScalerTarget | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [statusResult, targetsResult] = await Promise.all([
        orchestrationApi.autoscaling.getStatus(),
        orchestrationApi.autoscaling.listTargets(),
      ]);
      setStatus(statusResult);
      setTargets(targetsResult.targets ?? []);
    } catch (loadError) {
      setError(errorText(loadError));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const openCreate = () => {
    setEditorTargetId(null);
    setEditorOpen(true);
  };

  const openEdit = (id: string) => {
    setEditorTargetId(id);
    setEditorOpen(true);
  };

  return (
    <div className="space-y-4">
      {error ? <ErrorAlert message={error} onRetry={() => void load()} /> : null}

      {status ? (
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Autoscaler status</CardTitle>
            <CardDescription>
              Recommendations come from the CPU and memory use of the host the autoscaler runs on,
              sampled every 30 seconds. There is no scaling actuator.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <dl className="grid grid-cols-2 gap-3 text-sm md:grid-cols-4">
              <div>
                <dt className="text-muted-foreground">Running</dt>
                <dd>
                  <Badge variant={status.running ? 'success' : 'secondary'}>
                    {status.running ? 'yes' : 'no'}
                  </Badge>
                </dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Targets</dt>
                <dd className="font-medium">{status.targets_count}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Decisions</dt>
                <dd className="font-medium">{status.decisions_count}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Predictions</dt>
                <dd className="font-medium">{status.predictions_count}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Last decision</dt>
                <dd className="font-medium">{formatTimestamp(status.last_decision_time)}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Uptime</dt>
                <dd className="font-medium">{formatDuration(status.uptime)}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Model</dt>
                <dd className="font-medium">
                  {status.model_info?.data_points ? status.model_info.model_type : 'not trained yet'}
                </dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Fit quality</dt>
                <dd className="font-medium">
                  {status.model_info?.data_points
                    ? formatPercent(status.model_info.accuracy, 1)
                    : '—'}
                </dd>
              </div>
            </dl>
          </CardContent>
        </Card>
      ) : null}

      <Card>
        <CardHeader className="flex flex-row items-start justify-between space-y-0">
          <div>
            <CardTitle className="text-base">Targets</CardTitle>
            <CardDescription>
              Only registered targets are evaluated. A recommendation raises an alert; nothing is
              scaled.
            </CardDescription>
          </div>
          <div className="flex gap-2">
            <Button variant="outline" size="sm" onClick={() => void load()} disabled={loading}>
              <RefreshCw className="mr-1 h-3 w-3" aria-hidden="true" />
              Refresh
            </Button>
            <Button size="sm" onClick={openCreate}>
              <Plus className="mr-1 h-4 w-4" aria-hidden="true" />
              New target
            </Button>
          </div>
        </CardHeader>
        <CardContent>
          {loading && targets.length === 0 ? <Skeleton className="h-32 w-full" /> : null}
          {!loading && targets.length === 0 && !error ? (
            <EmptyState
              icon={<Cpu className="h-8 w-8" aria-hidden="true" />}
              title="No autoscaling targets"
              description="Add a VM, node or cluster target to get scaling recommendations for it."
              action={
                <Button size="sm" onClick={openCreate}>
                  <Plus className="mr-1 h-4 w-4" aria-hidden="true" />
                  New target
                </Button>
              }
            />
          ) : null}
          {targets.length > 0 ? (
            <Table>
              <TableCaption className="sr-only">Autoscaling targets</TableCaption>
              <TableHeader>
                <TableRow>
                  <TableHead>Id</TableHead>
                  <TableHead>Type</TableHead>
                  <TableHead>State</TableHead>
                  <TableHead>CPU up / down</TableHead>
                  <TableHead>Memory up / down</TableHead>
                  <TableHead>Replicas</TableHead>
                  <TableHead>Updated</TableHead>
                  <TableHead className="text-right">Actions</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {targets.map((target) => (
                  <TableRow key={target.id}>
                    <TableCell className="font-mono text-xs">{target.id}</TableCell>
                    <TableCell>{target.type}</TableCell>
                    <TableCell>
                      <EnabledBadge enabled={target.enabled} />
                    </TableCell>
                    <TableCell>
                      {formatPercent(target.thresholds?.cpu_scale_up_threshold, 0)} /{' '}
                      {formatPercent(target.thresholds?.cpu_scale_down_threshold, 0)}
                    </TableCell>
                    <TableCell>
                      {formatPercent(target.thresholds?.memory_scale_up_threshold, 0)} /{' '}
                      {formatPercent(target.thresholds?.memory_scale_down_threshold, 0)}
                    </TableCell>
                    <TableCell>
                      {target.thresholds?.min_replicas ?? '—'} to{' '}
                      {target.thresholds?.max_replicas ?? '—'}
                    </TableCell>
                    <TableCell>{formatTimestamp(target.updated_at)}</TableCell>
                    <TableCell className="text-right">
                      <div className="flex justify-end gap-1">
                        <Button
                          variant="ghost"
                          size="sm"
                          aria-label={`Edit autoscaling target ${target.id}`}
                          onClick={() => openEdit(target.id)}
                        >
                          Edit
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          aria-label={`View scaling decision for ${target.id}`}
                          onClick={() => setDecisionTargetId(target.id)}
                        >
                          Decision
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          aria-label={`View scaling prediction for ${target.id}`}
                          onClick={() => setPredictionTargetId(target.id)}
                        >
                          Prediction
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          aria-label={`Delete autoscaling target ${target.id}`}
                          onClick={() => setDeleteTarget(target)}
                        >
                          <Trash2 className="h-4 w-4" aria-hidden="true" />
                        </Button>
                      </div>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          ) : null}
        </CardContent>
      </Card>

      <AutoScalingTargetDialog
        open={editorOpen}
        targetId={editorTargetId}
        onClose={() => setEditorOpen(false)}
        onSaved={() => {
          setEditorOpen(false);
          void load();
        }}
      />

      <ScalingDecisionDialog
        targetId={decisionTargetId}
        onClose={() => setDecisionTargetId(null)}
      />

      <PredictionDialog targetId={predictionTargetId} onClose={() => setPredictionTargetId(null)} />

      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title="Delete autoscaling target"
        description={`Remove target ${deleteTarget?.id ?? ''}? Its thresholds are dropped and it is no longer evaluated.`}
        confirmLabel="Delete target"
        busyLabel="Deleting"
        onCancel={() => setDeleteTarget(null)}
        onConfirm={async () => {
          if (!deleteTarget) {
            return;
          }
          await orchestrationApi.autoscaling.deleteTarget(deleteTarget.id);
          setDeleteTarget(null);
          await load();
        }}
      />
    </div>
  );
}

// ---------------------------------------------------------------------------
// Healing

const HEALING_TYPES = ['vm', 'node', 'service', 'cluster'];
const HEALTH_CHECK_TYPES = ['metrics', 'http', 'tcp', 'ping', 'custom'];
const BACKOFF_STRATEGIES = ['exponential', 'fixed', 'linear'];

type HealingFormState = {
  id: string;
  type: string;
  name: string;
  enabled: boolean;
  intervalSeconds: string;
  timeoutSeconds: string;
  failureThreshold: string;
  checkType: string;
  autoRecovery: boolean;
  maxAttempts: string;
  recoveryTimeoutSeconds: string;
  backoff: string;
};

const EMPTY_HEALING_FORM: HealingFormState = {
  id: '',
  type: 'vm',
  name: '',
  enabled: true,
  intervalSeconds: '30',
  timeoutSeconds: '10',
  failureThreshold: '5',
  checkType: 'metrics',
  autoRecovery: true,
  maxAttempts: '3',
  recoveryTimeoutSeconds: '600',
  backoff: 'exponential',
};

function healingToForm(target: HealingTarget): HealingFormState {
  return {
    id: target.id,
    type: target.type,
    name: target.name,
    enabled: target.enabled,
    intervalSeconds: String(
      Math.round(durationToSeconds(target.health_check_config?.interval ?? 0)) || 30,
    ),
    timeoutSeconds: String(
      Math.round(durationToSeconds(target.health_check_config?.timeout ?? 0)) || 10,
    ),
    failureThreshold: String(target.health_check_config?.failure_threshold ?? 5),
    checkType: target.health_check_config?.check_type ?? 'metrics',
    autoRecovery: target.recovery_config?.enable_auto_recovery ?? true,
    maxAttempts: String(target.recovery_config?.max_recovery_attempts ?? 3),
    recoveryTimeoutSeconds: String(
      Math.round(durationToSeconds(target.recovery_config?.recovery_timeout ?? 0)) || 600,
    ),
    backoff: target.recovery_config?.backoff_strategy ?? 'exponential',
  };
}

function formToHealingTarget(form: HealingFormState): HealingTarget {
  const id = form.id.trim();
  if (!id) {
    throw new Error('Target id is required.');
  }
  const now = new Date().toISOString();
  return {
    id,
    type: form.type,
    name: form.name.trim() || id,
    enabled: form.enabled,
    health_check_config: {
      interval: secondsToDuration(parseNumber(form.intervalSeconds, 30)),
      timeout: secondsToDuration(parseNumber(form.timeoutSeconds, 10)),
      healthy_threshold: 3,
      unhealthy_threshold: 2,
      failure_threshold: parseInteger(form.failureThreshold, 5),
      check_type: form.checkType,
      enable_proactive_checks: true,
    },
    recovery_config: {
      enable_auto_recovery: form.autoRecovery,
      max_recovery_attempts: parseInteger(form.maxAttempts, 3),
      recovery_timeout: secondsToDuration(parseNumber(form.recoveryTimeoutSeconds, 600)),
      backoff_strategy: form.backoff,
    },
    created_at: now,
    updated_at: now,
  };
}

function HealingTargetDialog({
  open,
  targetId,
  onClose,
  onSaved,
}: {
  open: boolean;
  targetId: string | null;
  onClose: () => void;
  onSaved: () => void;
}) {
  const [form, setForm] = useState<HealingFormState>(EMPTY_HEALING_FORM);
  const [loaded, setLoaded] = useState<HealingTarget | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) {
      return undefined;
    }
    setSaveError(null);
    if (!targetId) {
      setLoaded(null);
      setLoadError(null);
      setForm(EMPTY_HEALING_FORM);
      return undefined;
    }
    let cancelled = false;
    setLoading(true);
    setLoadError(null);
    orchestrationApi.healing
      .getTarget(targetId)
      .then((target) => {
        if (cancelled) {
          return;
        }
        setLoaded(target);
        setForm(healingToForm(target));
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          setLoadError(errorText(error));
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [open, targetId]);

  const update = <K extends keyof HealingFormState>(key: K, value: HealingFormState[K]) => {
    setForm((current) => ({ ...current, [key]: value }));
  };

  const submit = async () => {
    setSaving(true);
    setSaveError(null);
    try {
      const target = formToHealingTarget({ ...form, id: targetId ?? form.id });
      if (targetId) {
        await orchestrationApi.healing.updateTarget(targetId, {
          ...target,
          ...(loaded ? { created_at: loaded.created_at } : {}),
        });
      } else {
        await orchestrationApi.healing.createTarget(target);
      }
      onSaved();
    } catch (error) {
      setSaveError(errorText(error));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={(next) => (next ? undefined : onClose())}>
      <DialogContent className="max-h-[90vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>{targetId ? 'Edit healing target' : 'New healing target'}</DialogTitle>
          <DialogDescription>
            For a VM target the id is the VM id; the healing adapter restarts it through the
            restart supervisor or queues a fabric transfer. Other target types answer an explicit
            unsupported error when healed.
          </DialogDescription>
        </DialogHeader>

        {loadError ? <ErrorAlert message={loadError} /> : null}
        {loading ? <Skeleton className="h-40 w-full" /> : null}

        {!loading ? (
          <div className="grid gap-4">
            <div className="grid gap-2">
              <Label htmlFor="healing-target-id">Target id</Label>
              <Input
                id="healing-target-id"
                value={form.id}
                disabled={Boolean(targetId)}
                onChange={(event) => update('id', event.target.value)}
                placeholder="VM id for a VM target"
              />
            </div>
            <div className="grid gap-2">
              <Label htmlFor="healing-target-name">Name</Label>
              <Input
                id="healing-target-name"
                value={form.name}
                onChange={(event) => update('name', event.target.value)}
                placeholder="Display name"
              />
            </div>
            <div className="grid gap-2">
              <Label htmlFor="healing-target-type">Target type</Label>
              <Select value={form.type} onValueChange={(value) => update('type', value)}>
                <SelectTrigger id="healing-target-type" aria-label="Healing target type">
                  <SelectValue placeholder="Select a type" />
                </SelectTrigger>
                <SelectContent>
                  {HEALING_TYPES.map((type) => (
                    <SelectItem key={type} value={type}>
                      {type}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="flex items-center justify-between rounded-md border p-3">
              <div>
                <Label htmlFor="healing-target-enabled">Enabled</Label>
                <p className="text-xs text-muted-foreground">
                  Disabled targets are registered but not health checked.
                </p>
              </div>
              <Switch
                id="healing-target-enabled"
                checked={form.enabled}
                onCheckedChange={(checked) => update('enabled', checked)}
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="grid gap-2">
                <Label htmlFor="healing-check-type">Health check type</Label>
                <Select value={form.checkType} onValueChange={(value) => update('checkType', value)}>
                  <SelectTrigger id="healing-check-type" aria-label="Health check type">
                    <SelectValue placeholder="Select a check" />
                  </SelectTrigger>
                  <SelectContent>
                    {HEALTH_CHECK_TYPES.map((type) => (
                      <SelectItem key={type} value={type}>
                        {type}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div className="grid gap-2">
                <Label htmlFor="healing-failure-threshold">Failure threshold</Label>
                <Input
                  id="healing-failure-threshold"
                  type="number"
                  min="1"
                  value={form.failureThreshold}
                  onChange={(event) => update('failureThreshold', event.target.value)}
                />
              </div>
              <div className="grid gap-2">
                <Label htmlFor="healing-interval">Check interval (seconds)</Label>
                <Input
                  id="healing-interval"
                  type="number"
                  min="1"
                  value={form.intervalSeconds}
                  onChange={(event) => update('intervalSeconds', event.target.value)}
                />
              </div>
              <div className="grid gap-2">
                <Label htmlFor="healing-timeout">Check timeout (seconds)</Label>
                <Input
                  id="healing-timeout"
                  type="number"
                  min="1"
                  value={form.timeoutSeconds}
                  onChange={(event) => update('timeoutSeconds', event.target.value)}
                />
              </div>
            </div>

            <div className="flex items-center justify-between rounded-md border p-3">
              <div>
                <Label htmlFor="healing-auto-recovery">Automatic recovery</Label>
                <p className="text-xs text-muted-foreground">
                  Unchecked leaves recovery to a manual heal.
                </p>
              </div>
              <Switch
                id="healing-auto-recovery"
                checked={form.autoRecovery}
                onCheckedChange={(checked) => update('autoRecovery', checked)}
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="grid gap-2">
                <Label htmlFor="healing-max-attempts">Max recovery attempts</Label>
                <Input
                  id="healing-max-attempts"
                  type="number"
                  min="1"
                  value={form.maxAttempts}
                  onChange={(event) => update('maxAttempts', event.target.value)}
                />
              </div>
              <div className="grid gap-2">
                <Label htmlFor="healing-recovery-timeout">Recovery timeout (seconds)</Label>
                <Input
                  id="healing-recovery-timeout"
                  type="number"
                  min="1"
                  value={form.recoveryTimeoutSeconds}
                  onChange={(event) => update('recoveryTimeoutSeconds', event.target.value)}
                />
              </div>
              <div className="grid gap-2">
                <Label htmlFor="healing-backoff">Backoff strategy</Label>
                <Select value={form.backoff} onValueChange={(value) => update('backoff', value)}>
                  <SelectTrigger id="healing-backoff" aria-label="Backoff strategy">
                    <SelectValue placeholder="Select a strategy" />
                  </SelectTrigger>
                  <SelectContent>
                    {BACKOFF_STRATEGIES.map((strategy) => (
                      <SelectItem key={strategy} value={strategy}>
                        {strategy}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            </div>

            {saveError ? <ErrorAlert message={saveError} /> : null}
          </div>
        ) : null}

        <DialogFooter>
          <Button variant="outline" onClick={onClose} disabled={saving}>
            Cancel
          </Button>
          <Button onClick={submit} disabled={saving || loading || Boolean(loadError)}>
            {saving ? <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" /> : null}
            {targetId ? 'Save target' : 'Create target'}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function HealthDialog({ targetId, onClose }: { targetId: string | null; onClose: () => void }) {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!targetId) {
      return undefined;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    setHealth(null);
    orchestrationApi.healing
      .getHealth(targetId)
      .then((result) => {
        if (!cancelled) {
          setHealth(result);
        }
      })
      .catch((loadError: unknown) => {
        if (!cancelled) {
          setError(errorText(loadError));
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [targetId]);

  return (
    <Dialog open={Boolean(targetId)} onOpenChange={(next) => (next ? undefined : onClose())}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Health of {targetId}</DialogTitle>
          <DialogDescription>The latest health sample recorded by the controller.</DialogDescription>
        </DialogHeader>
        {loading ? <Skeleton className="h-32 w-full" /> : null}
        {error ? <ErrorAlert message={error} /> : null}
        {health ? (
          <div className="space-y-3">
            <div className="flex items-center gap-2">
              <Badge variant={health.healthy ? 'success' : 'destructive'}>
                {health.healthy ? 'healthy' : 'unhealthy'}
              </Badge>
              <span className="text-sm text-muted-foreground">
                score {formatDecimal(health.health_score)}
              </span>
            </div>
            <dl className="grid grid-cols-2 gap-2 text-sm">
              <div>
                <dt className="text-muted-foreground">Last check</dt>
                <dd>{formatTimestamp(health.last_check_time)}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Uptime</dt>
                <dd>
                  {typeof health.uptime_percentage === 'number'
                    ? `${formatDecimal(health.uptime_percentage, 1)}% (${health.healthy_checks} of ${health.total_checks} checks)`
                    : 'no checks yet'}
                </dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Consecutive failures</dt>
                <dd>{health.consecutive_failures}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Consecutive successes</dt>
                <dd>{health.consecutive_success}</dd>
              </div>
            </dl>
            {health.failure_reason ? (
              <p className="text-sm text-destructive">{health.failure_reason}</p>
            ) : null}
            {health.recovery_status ? (
              <div className="rounded-md border p-3 text-sm">
                <p className="font-medium">Recovery</p>
                <p className="text-muted-foreground">
                  {health.recovery_status.in_progress ? 'in progress' : 'idle'} · attempts{' '}
                  {health.recovery_status.attempts} of {health.recovery_status.max_attempts}
                  {health.recovery_status.current_strategy
                    ? ` · strategy ${health.recovery_status.current_strategy}`
                    : ''}
                </p>
              </div>
            ) : null}
          </div>
        ) : null}
        <DialogFooter>
          <Button variant="outline" onClick={onClose}>
            Close
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function HistoryDialog({ targetId, onClose }: { targetId: string | null; onClose: () => void }) {
  const [history, setHistory] = useState<HealingDecision[]>([]);
  const [limit, setLimit] = useState('10');
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const load = useCallback(async (id: string, requestedLimit: number) => {
    setLoading(true);
    setError(null);
    try {
      const result = await orchestrationApi.healing.getHistory(id, requestedLimit);
      setHistory(result.history ?? []);
    } catch (loadError) {
      setError(errorText(loadError));
      setHistory([]);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!targetId) {
      return;
    }
    void load(targetId, 10);
    // The limit is applied by the Load button; opening always asks for 10.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [targetId, load]);

  return (
    <Dialog open={Boolean(targetId)} onOpenChange={(next) => (next ? undefined : onClose())}>
      <DialogContent className="max-w-3xl">
        <DialogHeader>
          <DialogTitle>Healing history of {targetId}</DialogTitle>
          <DialogDescription>Most recent healing decisions first.</DialogDescription>
        </DialogHeader>
        <div className="flex items-end gap-2">
          <div className="grid w-32 gap-2">
            <Label htmlFor="history-limit">Limit</Label>
            <Input
              id="history-limit"
              type="number"
              min="1"
              value={limit}
              onChange={(event) => setLimit(event.target.value)}
            />
          </div>
          <Button
            variant="outline"
            onClick={() => targetId && void load(targetId, parseInteger(limit, 10))}
            disabled={loading}
          >
            Load
          </Button>
        </div>
        {loading ? <Skeleton className="h-32 w-full" /> : null}
        {error ? <ErrorAlert message={error} /> : null}
        {!loading && !error && history.length === 0 ? (
          <p className="text-sm text-muted-foreground">No healing decisions recorded yet.</p>
        ) : null}
        {history.length > 0 ? (
          <Table>
            <TableCaption className="sr-only">Healing decisions</TableCaption>
            <TableHeader>
              <TableRow>
                <TableHead>Decided</TableHead>
                <TableHead>Strategy</TableHead>
                <TableHead>Status</TableHead>
                <TableHead>Actions</TableHead>
                <TableHead>Reason</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {history.map((decision) => (
                <TableRow key={decision.id}>
                  <TableCell>{formatTimestamp(decision.decision_time)}</TableCell>
                  <TableCell>{decision.strategy}</TableCell>
                  <TableCell>
                    <Badge
                      variant={
                        decision.status === 'successful'
                          ? 'success'
                          : decision.status === 'failed'
                            ? 'destructive'
                            : 'secondary'
                      }
                    >
                      {decision.status}
                    </Badge>
                  </TableCell>
                  <TableCell>{decision.actions?.length ?? 0}</TableCell>
                  <TableCell className="max-w-xs truncate text-xs" title={decision.reason}>
                    {decision.reason}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        ) : null}
        <DialogFooter>
          <Button variant="outline" onClick={onClose}>
            Close
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function HealDialog({
  targetId,
  onClose,
  onHealed,
}: {
  targetId: string | null;
  onClose: () => void;
  onHealed: (decision: HealingDecision) => void;
}) {
  const [reason, setReason] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!targetId) {
      setReason('');
      setError(null);
      setBusy(false);
    }
  }, [targetId]);

  const submit = async () => {
    if (!targetId) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const decision = await orchestrationApi.healing.heal(
        targetId,
        reason.trim() || 'manual heal from the admin panel',
      );
      onHealed(decision);
    } catch (healError) {
      setError(errorText(healError));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog open={Boolean(targetId)} onOpenChange={(next) => (next ? undefined : onClose())}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Heal {targetId}</DialogTitle>
          <DialogDescription>
            This triggers the healing controller now. VM targets are restarted through the restart
            supervisor or migrated to a peer with capacity; other target types answer an explicit
            unsupported error from the server.
          </DialogDescription>
        </DialogHeader>
        <div className="grid gap-2">
          <Label htmlFor="heal-reason">Reason</Label>
          <Textarea
            id="heal-reason"
            value={reason}
            onChange={(event) => setReason(event.target.value)}
            placeholder="Recorded on the healing decision"
          />
        </div>
        {error ? <ErrorAlert message={error} /> : null}
        <DialogFooter>
          <Button variant="outline" onClick={onClose} disabled={busy}>
            Cancel
          </Button>
          <Button onClick={submit} disabled={busy}>
            {busy ? <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" /> : null}
            Trigger healing
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function HealingSection() {
  const [status, setStatus] = useState<HealingControllerStatus | null>(null);
  const [targets, setTargets] = useState<HealingTarget[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [editorTargetId, setEditorTargetId] = useState<string | null>(null);
  const [editorOpen, setEditorOpen] = useState(false);
  const [healthTargetId, setHealthTargetId] = useState<string | null>(null);
  const [historyTargetId, setHistoryTargetId] = useState<string | null>(null);
  const [healTargetId, setHealTargetId] = useState<string | null>(null);
  const [lastHeal, setLastHeal] = useState<HealingDecision | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<HealingTarget | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [statusResult, targetsResult] = await Promise.all([
        orchestrationApi.healing.getStatus(),
        orchestrationApi.healing.listTargets(),
      ]);
      setStatus(statusResult);
      setTargets(targetsResult.targets ?? []);
    } catch (loadError) {
      setError(errorText(loadError));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="space-y-4">
      {error ? <ErrorAlert message={error} onRetry={() => void load()} /> : null}

      {lastHeal ? (
        <Alert>
          <CheckCircle2 className="h-4 w-4" />
          <AlertTitle>Healing decision {lastHeal.status}</AlertTitle>
          <AlertDescription>
            {lastHeal.strategy || 'no strategy'} · {lastHeal.actions?.length ?? 0} action(s) ·{' '}
            {lastHeal.reason}
          </AlertDescription>
        </Alert>
      ) : null}

      {status ? (
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Healing status</CardTitle>
            <CardDescription>
              Health checks run every {formatDuration(status.monitoring_interval)}.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <dl className="grid grid-cols-2 gap-3 text-sm md:grid-cols-4">
              <div>
                <dt className="text-muted-foreground">Running</dt>
                <dd>
                  <Badge variant={status.running ? 'success' : 'secondary'}>
                    {status.running ? 'yes' : 'no'}
                  </Badge>
                </dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Targets</dt>
                <dd className="font-medium">{status.targets_count}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Active healings</dt>
                <dd className="font-medium">{status.active_healings}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Attempts</dt>
                <dd className="font-medium">{status.healing_attempts}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Successful</dt>
                <dd className="font-medium">{status.successful_healing}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Failed</dt>
                <dd className="font-medium">{status.failed_healing}</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">Success rate</dt>
                <dd className="font-medium">{formatPercent(status.success_rate / 100, 1)}</dd>
              </div>
            </dl>
          </CardContent>
        </Card>
      ) : null}

      <Card>
        <CardHeader className="flex flex-row items-start justify-between space-y-0">
          <div>
            <CardTitle className="text-base">Targets</CardTitle>
            <CardDescription>
              Only registered targets are checked and healed. A VM target id is the VM id.
            </CardDescription>
          </div>
          <div className="flex gap-2">
            <Button variant="outline" size="sm" onClick={() => void load()} disabled={loading}>
              <RefreshCw className="mr-1 h-3 w-3" aria-hidden="true" />
              Refresh
            </Button>
            <Button
              size="sm"
              onClick={() => {
                setEditorTargetId(null);
                setEditorOpen(true);
              }}
            >
              <Plus className="mr-1 h-4 w-4" aria-hidden="true" />
              New target
            </Button>
          </div>
        </CardHeader>
        <CardContent>
          {loading && targets.length === 0 ? <Skeleton className="h-32 w-full" /> : null}
          {!loading && targets.length === 0 && !error ? (
            <EmptyState
              icon={<HeartPulse className="h-8 w-8" aria-hidden="true" />}
              title="No healing targets"
              description="Register a VM, node, service or cluster target to have its health checked."
              action={
                <Button
                  size="sm"
                  onClick={() => {
                    setEditorTargetId(null);
                    setEditorOpen(true);
                  }}
                >
                  <Plus className="mr-1 h-4 w-4" aria-hidden="true" />
                  New target
                </Button>
              }
            />
          ) : null}
          {targets.length > 0 ? (
            <Table>
              <TableCaption className="sr-only">Healing targets</TableCaption>
              <TableHeader>
                <TableRow>
                  <TableHead>Id</TableHead>
                  <TableHead>Name</TableHead>
                  <TableHead>Type</TableHead>
                  <TableHead>State</TableHead>
                  <TableHead>Check</TableHead>
                  <TableHead>Interval</TableHead>
                  <TableHead>Attempts</TableHead>
                  <TableHead className="text-right">Actions</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {targets.map((target) => (
                  <TableRow key={target.id}>
                    <TableCell className="font-mono text-xs">{target.id}</TableCell>
                    <TableCell>{target.name}</TableCell>
                    <TableCell>{target.type}</TableCell>
                    <TableCell>
                      <EnabledBadge enabled={target.enabled} />
                    </TableCell>
                    <TableCell>{target.health_check_config?.check_type ?? '—'}</TableCell>
                    <TableCell>{formatDuration(target.health_check_config?.interval)}</TableCell>
                    <TableCell>
                      {target.recovery_config?.max_recovery_attempts ?? '—'}
                    </TableCell>
                    <TableCell className="text-right">
                      <div className="flex flex-wrap justify-end gap-1">
                        <Button
                          variant="ghost"
                          size="sm"
                          aria-label={`View health of healing target ${target.id}`}
                          onClick={() => setHealthTargetId(target.id)}
                        >
                          Health
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          aria-label={`View healing history of ${target.id}`}
                          onClick={() => setHistoryTargetId(target.id)}
                        >
                          History
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          aria-label={`Heal target ${target.id}`}
                          onClick={() => setHealTargetId(target.id)}
                        >
                          Heal
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          aria-label={`Edit healing target ${target.id}`}
                          onClick={() => {
                            setEditorTargetId(target.id);
                            setEditorOpen(true);
                          }}
                        >
                          Edit
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          aria-label={`Delete healing target ${target.id}`}
                          onClick={() => setDeleteTarget(target)}
                        >
                          <Trash2 className="h-4 w-4" aria-hidden="true" />
                        </Button>
                      </div>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          ) : null}
        </CardContent>
      </Card>

      <HealingTargetDialog
        open={editorOpen}
        targetId={editorTargetId}
        onClose={() => setEditorOpen(false)}
        onSaved={() => {
          setEditorOpen(false);
          void load();
        }}
      />

      <HealthDialog targetId={healthTargetId} onClose={() => setHealthTargetId(null)} />
      <HistoryDialog targetId={historyTargetId} onClose={() => setHistoryTargetId(null)} />
      <HealDialog
        targetId={healTargetId}
        onClose={() => setHealTargetId(null)}
        onHealed={(decision) => {
          setLastHeal(decision);
          setHealTargetId(null);
          void load();
        }}
      />

      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title="Delete healing target"
        description={`Remove target ${deleteTarget?.id ?? ''}? Its health checks stop immediately.`}
        confirmLabel="Delete target"
        busyLabel="Deleting"
        onCancel={() => setDeleteTarget(null)}
        onConfirm={async () => {
          if (!deleteTarget) {
            return;
          }
          await orchestrationApi.healing.deleteTarget(deleteTarget.id);
          setDeleteTarget(null);
          await load();
        }}
      />
    </div>
  );
}

// ---------------------------------------------------------------------------
// Placement

const PLACEMENT_STRATEGIES = [
  { value: 'balanced', label: 'balanced: the node with the most room' },
  { value: 'consolidated', label: 'consolidated: fill nodes first' },
];

function parseJsonArray(value: string, label: string): Record<string, unknown>[] | undefined {
  const trimmed = value.trim();
  if (!trimmed) {
    return undefined;
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch (error) {
    throw new Error(`${label} is not valid JSON: ${errorText(error)}`);
  }
  if (!Array.isArray(parsed)) {
    throw new Error(`${label} must be a JSON array.`);
  }
  return parsed as Record<string, unknown>[];
}

function PlacementDecisionDetails({ decision }: { decision: PlacementDecision }) {
  return (
    <>
      <div className="flex flex-wrap items-center gap-3">
        <Badge variant="success">{decision.selected_node}</Badge>
        <span className="text-sm text-muted-foreground">
          score {formatDecimal(decision.score)} · confidence {formatPercent(decision.confidence, 1)}
        </span>
      </div>
      <p className="text-sm">{decision.explanation}</p>
      {decision.alternatives?.length > 0 ? (
        <Table>
          <TableCaption className="sr-only">Alternative nodes</TableCaption>
          <TableHeader>
            <TableRow>
              <TableHead>Node</TableHead>
              <TableHead>Score</TableHead>
              <TableHead>Explanation</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {decision.alternatives.map((alternative) => (
              <TableRow key={alternative.node_id}>
                <TableCell className="font-mono text-xs">{alternative.node_id}</TableCell>
                <TableCell>{formatDecimal(alternative.score)}</TableCell>
                <TableCell className="text-xs">{alternative.explanation}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      ) : (
        <p className="text-sm text-muted-foreground">No alternatives were scored.</p>
      )}
      {decision.metadata ? <JsonBlock value={decision.metadata} /> : null}
    </>
  );
}

function PlacementSection() {
  const [vmId, setVmId] = useState('');
  const [cpuCores, setCpuCores] = useState('2');
  const [memoryMb, setMemoryMb] = useState('2048');
  const [storageGb, setStorageGb] = useState('20');
  const [strategy, setStrategy] = useState('balanced');
  const [excludeNodes, setExcludeNodes] = useState('');
  const [constraints, setConstraints] = useState('');
  const [preferences, setPreferences] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [decision, setDecision] = useState<PlacementDecision | null>(null);
  const [lookupId, setLookupId] = useState('');
  const [lookupBusy, setLookupBusy] = useState(false);
  const [lookupError, setLookupError] = useState<string | null>(null);
  const [lookupResult, setLookupResult] = useState<PlacementDecision | null>(null);

  const submit = async () => {
    setBusy(true);
    setError(null);
    setDecision(null);
    try {
      const trimmedVmId = vmId.trim();
      if (!trimmedVmId) {
        throw new Error('VM id is required.');
      }
      const excluded = excludeNodes
        .split(',')
        .map((node) => node.trim())
        .filter((node) => node.length > 0);
      const parsedConstraints = parseJsonArray(constraints, 'Constraints');
      const parsedPreferences = parseJsonArray(preferences, 'Preferences');
      const result = await orchestrationApi.placement.create({
        vm_id: trimmedVmId,
        vm_spec: {
          cpu_cores: parseInteger(cpuCores, 2),
          memory_mb: parseInteger(memoryMb, 2048),
          storage_gb: parseInteger(storageGb, 20),
        },
        strategy,
        ...(excluded.length > 0 ? { exclude_nodes: excluded } : {}),
        ...(parsedConstraints ? { constraints: parsedConstraints } : {}),
        ...(parsedPreferences ? { preferences: parsedPreferences } : {}),
      });
      setDecision(result);
      setLookupId(result.request_id);
      setLookupResult(null);
      setLookupError(null);
    } catch (placementError) {
      setError(errorText(placementError));
    } finally {
      setBusy(false);
    }
  };

  const lookup = async () => {
    const id = lookupId.trim();
    if (!id) {
      setLookupError('Enter a placement request id.');
      return;
    }
    setLookupBusy(true);
    setLookupError(null);
    setLookupResult(null);
    try {
      setLookupResult(await orchestrationApi.placement.get(id));
    } catch (placementError) {
      setLookupError(errorText(placementError));
    } finally {
      setLookupBusy(false);
    }
  };

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle className="text-base">Request a placement</CardTitle>
          <CardDescription>
            POST /api/orchestration/placement scores the fabric&apos;s nodes by their measured
            capacity, returns one decision and stores it under its request id. It is a preview:
            nothing is created, and creating a VM runs the scheduler&apos;s own placement.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid gap-3 md:grid-cols-2">
            <div className="grid gap-2">
              <Label htmlFor="placement-vm-id">VM id</Label>
              <Input
                id="placement-vm-id"
                value={vmId}
                onChange={(event) => setVmId(event.target.value)}
                placeholder="vm id the decision is for"
              />
            </div>
            <div className="grid gap-2">
              <Label htmlFor="placement-strategy">Strategy</Label>
              <Select value={strategy} onValueChange={setStrategy}>
                <SelectTrigger id="placement-strategy" aria-label="Placement strategy">
                  <SelectValue placeholder="Select a strategy" />
                </SelectTrigger>
                <SelectContent>
                  {PLACEMENT_STRATEGIES.map(({ value, label }) => (
                    <SelectItem key={value} value={value}>
                      {label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="grid gap-2">
              <Label htmlFor="placement-cpu">vCPUs</Label>
              <Input
                id="placement-cpu"
                type="number"
                min="1"
                value={cpuCores}
                onChange={(event) => setCpuCores(event.target.value)}
              />
            </div>
            <div className="grid gap-2">
              <Label htmlFor="placement-memory">Memory (MB)</Label>
              <Input
                id="placement-memory"
                type="number"
                min="1"
                value={memoryMb}
                onChange={(event) => setMemoryMb(event.target.value)}
              />
            </div>
            <div className="grid gap-2">
              <Label htmlFor="placement-storage">Storage (GB)</Label>
              <Input
                id="placement-storage"
                type="number"
                min="1"
                value={storageGb}
                onChange={(event) => setStorageGb(event.target.value)}
              />
            </div>
            <div className="grid gap-2">
              <Label htmlFor="placement-exclude">Exclude nodes</Label>
              <Input
                id="placement-exclude"
                value={excludeNodes}
                onChange={(event) => setExcludeNodes(event.target.value)}
                placeholder="comma separated node ids"
              />
            </div>
          </div>
          <div className="grid gap-3 md:grid-cols-2">
            <div className="grid gap-2">
              <Label htmlFor="placement-constraints">Constraints (JSON array)</Label>
              <Textarea
                id="placement-constraints"
                value={constraints}
                onChange={(event) => setConstraints(event.target.value)}
                placeholder='[{"type":"affinity","enforcement":"hard","parameters":{}}]'
              />
            </div>
            <div className="grid gap-2">
              <Label htmlFor="placement-preferences">Preferences (JSON array)</Label>
              <Textarea
                id="placement-preferences"
                value={preferences}
                onChange={(event) => setPreferences(event.target.value)}
                placeholder='[{"type":"locality","weight":0.5}]'
              />
            </div>
          </div>
          {error ? <ErrorAlert message={error} /> : null}
          <Button onClick={submit} disabled={busy}>
            {busy ? <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" /> : null}
            Request placement
          </Button>
        </CardContent>
      </Card>

      {decision ? (
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Decision {decision.request_id}</CardTitle>
            <CardDescription>Requested {formatTimestamp(decision.timestamp)}</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <PlacementDecisionDetails decision={decision} />
          </CardContent>
        </Card>
      ) : null}

      <Card>
        <CardHeader>
          <CardTitle className="text-base">Look up a stored decision</CardTitle>
          <CardDescription>
            GET /api/orchestration/placement/&#123;id&#125; returns the decision stored under a
            request id. The server keeps the newest 1000 in memory; a restart clears them.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="flex items-end gap-2">
            <div className="grid flex-1 gap-2">
              <Label htmlFor="placement-lookup">Request id</Label>
              <Input
                id="placement-lookup"
                value={lookupId}
                onChange={(event) => setLookupId(event.target.value)}
                placeholder="placement-..."
              />
            </div>
            <Button variant="outline" onClick={() => void lookup()} disabled={lookupBusy}>
              {lookupBusy ? (
                <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" />
              ) : null}
              Look up
            </Button>
          </div>
          {lookupError ? <ErrorAlert message={lookupError} /> : null}
          {lookupResult ? (
            <div className="space-y-4 rounded-md border p-3">
              <p className="text-sm font-medium">
                Stored decision {lookupResult.request_id} for VM {lookupResult.vm_id}
              </p>
              <PlacementDecisionDetails decision={lookupResult} />
            </div>
          ) : null}
        </CardContent>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Policies

const DEFAULT_EVALUATION_CONTEXT = `{
  "resource_type": "vm",
  "resource_id": ""
}`;

type PolicyFormState = {
  name: string;
  description: string;
  namespace: string;
  version: string;
  priority: string;
  enabled: boolean;
  tags: string;
  dsl: string;
  rules: string;
};

function policyToFormState(policy: OrchestrationPolicy | null): PolicyFormState {
  return {
    name: policy?.name ?? '',
    description: policy?.description ?? '',
    namespace: policy?.namespace ?? 'default',
    version: policy?.version ?? '1.0.0',
    priority: String(policy?.priority ?? 0),
    enabled: policy?.enabled ?? true,
    tags: (policy?.tags ?? []).join(', '),
    dsl: policy?.dsl ?? '',
    rules: JSON.stringify(policy?.rules ?? [], null, 2),
  };
}

function formStateToPolicy(form: PolicyFormState, existing: OrchestrationPolicy | null): OrchestrationPolicy {
  const name = form.name.trim();
  if (!name) {
    throw new Error('Policy name is required.');
  }
  let rules: OrchestrationPolicy['rules'];
  try {
    const parsed = JSON.parse(form.rules || '[]') as unknown;
    if (!Array.isArray(parsed)) {
      throw new Error('rules must be a JSON array.');
    }
    rules = parsed as OrchestrationPolicy['rules'];
  } catch (error) {
    throw new Error(`Rules are not valid JSON: ${errorText(error)}`);
  }
  const tags = form.tags
    .split(',')
    .map((tag) => tag.trim())
    .filter((tag) => tag.length > 0);
  return {
    id: existing?.id ?? '',
    name,
    description: form.description.trim(),
    version: form.version.trim() || '1.0.0',
    namespace: form.namespace.trim() || 'default',
    enabled: form.enabled,
    priority: parseInteger(form.priority, 0),
    selector: existing?.selector ?? null,
    rules,
    ...(form.dsl.trim() ? { dsl: form.dsl } : {}),
    created_at: existing?.created_at ?? '',
    updated_at: existing?.updated_at ?? '',
    created_by: existing?.created_by ?? '',
    ...(tags.length > 0 ? { tags } : {}),
  };
}

function PolicyEditorDialog({
  open,
  policyId,
  onClose,
  onSaved,
}: {
  open: boolean;
  policyId: string | null;
  onClose: () => void;
  onSaved: () => void;
}) {
  const [existing, setExisting] = useState<OrchestrationPolicy | null>(null);
  const [form, setForm] = useState<PolicyFormState>(policyToFormState(null));
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [validating, setValidating] = useState(false);
  const [validation, setValidation] = useState<PolicyValidationResult | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) {
      return undefined;
    }
    setSaveError(null);
    setValidation(null);
    setValidationError(null);
    if (!policyId) {
      setExisting(null);
      setLoadError(null);
      setForm(policyToFormState(null));
      return undefined;
    }
    let cancelled = false;
    setLoading(true);
    setLoadError(null);
    orchestrationApi.policies
      .get(policyId)
      .then((policy) => {
        if (cancelled) {
          return;
        }
        setExisting(policy);
        setForm(policyToFormState(policy));
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          setLoadError(errorText(error));
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [open, policyId]);

  const update = <K extends keyof PolicyFormState>(key: K, value: PolicyFormState[K]) => {
    setForm((current) => ({ ...current, [key]: value }));
  };

  const submit = async () => {
    setSaving(true);
    setSaveError(null);
    try {
      const policy = formStateToPolicy(form, existing);
      if (existing) {
        await orchestrationApi.policies.update(existing.id, policy);
      } else {
        await orchestrationApi.policies.create(policy);
      }
      onSaved();
    } catch (error) {
      setSaveError(errorText(error));
    } finally {
      setSaving(false);
    }
  };

  const validate = async () => {
    setValidating(true);
    setValidation(null);
    setValidationError(null);
    try {
      const policy = formStateToPolicy(form, existing);
      setValidation(await orchestrationApi.policies.validate(existing?.id ?? 'new', policy));
    } catch (error) {
      setValidationError(errorText(error));
    } finally {
      setValidating(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={(next) => (next ? undefined : onClose())}>
      <DialogContent className="max-h-[90vh] max-w-3xl overflow-y-auto">
        <DialogHeader>
          <DialogTitle>{policyId ? 'Edit policy' : 'New policy'}</DialogTitle>
          <DialogDescription>
            Rules are sent as the server policy document. Validate sends the same body to the
            validation route before saving.
          </DialogDescription>
        </DialogHeader>

        {loadError ? <ErrorAlert message={loadError} /> : null}
        {loading ? <Skeleton className="h-40 w-full" /> : null}

        {!loading ? (
          <div className="grid gap-4">
            <div className="grid gap-3 md:grid-cols-2">
              <div className="grid gap-2">
                <Label htmlFor="policy-name">Name</Label>
                <Input
                  id="policy-name"
                  value={form.name}
                  onChange={(event) => update('name', event.target.value)}
                />
              </div>
              <div className="grid gap-2">
                <Label htmlFor="policy-namespace">Namespace</Label>
                <Input
                  id="policy-namespace"
                  value={form.namespace}
                  onChange={(event) => update('namespace', event.target.value)}
                />
              </div>
              <div className="grid gap-2">
                <Label htmlFor="policy-version">Version</Label>
                <Input
                  id="policy-version"
                  value={form.version}
                  onChange={(event) => update('version', event.target.value)}
                />
              </div>
              <div className="grid gap-2">
                <Label htmlFor="policy-priority">Priority</Label>
                <Input
                  id="policy-priority"
                  type="number"
                  value={form.priority}
                  onChange={(event) => update('priority', event.target.value)}
                />
              </div>
            </div>
            <div className="grid gap-2">
              <Label htmlFor="policy-description">Description</Label>
              <Textarea
                id="policy-description"
                value={form.description}
                onChange={(event) => update('description', event.target.value)}
              />
            </div>
            <div className="grid gap-2">
              <Label htmlFor="policy-tags">Tags</Label>
              <Input
                id="policy-tags"
                value={form.tags}
                onChange={(event) => update('tags', event.target.value)}
                placeholder="comma separated"
              />
            </div>
            <div className="flex items-center justify-between rounded-md border p-3">
              <div>
                <Label htmlFor="policy-enabled">Enabled</Label>
                <p className="text-xs text-muted-foreground">
                  Disabled policies are stored but not evaluated.
                </p>
              </div>
              <Switch
                id="policy-enabled"
                checked={form.enabled}
                onCheckedChange={(checked) => update('enabled', checked)}
              />
            </div>
            <div className="grid gap-2">
              <Label htmlFor="policy-dsl">DSL</Label>
              <Textarea
                id="policy-dsl"
                value={form.dsl}
                onChange={(event) => update('dsl', event.target.value)}
                placeholder="Optional policy DSL expression"
              />
            </div>
            <div className="grid gap-2">
              <Label htmlFor="policy-rules">Rules (JSON array)</Label>
              <Textarea
                id="policy-rules"
                className="min-h-40 font-mono text-xs"
                value={form.rules}
                onChange={(event) => update('rules', event.target.value)}
              />
              <p className="text-xs text-muted-foreground">
                A condition may use cel_expression, e.g. metrics.cpu &gt; 0.8 &amp;&amp; labels.env ==
                &quot;prod&quot;. The namespace is resource_namespace.
              </p>
            </div>

            {validation ? (
              <Alert variant={validation.valid ? 'default' : 'destructive'}>
                {validation.valid ? (
                  <CheckCircle2 className="h-4 w-4" />
                ) : (
                  <XCircle className="h-4 w-4" />
                )}
                <AlertTitle>{validation.valid ? 'Policy is valid' : 'Policy is invalid'}</AlertTitle>
                <AlertDescription>
                  {validation.errors?.length || validation.warnings?.length ? (
                    <ul className="list-disc space-y-1 pl-4">
                      {(validation.errors ?? []).map((issue) => (
                        <li key={`error-${issue.field}-${issue.code}`}>
                          {issue.field}: {issue.message}
                        </li>
                      ))}
                      {(validation.warnings ?? []).map((issue) => (
                        <li key={`warning-${issue.field}-${issue.code}`}>
                          warning — {issue.field}: {issue.message}
                        </li>
                      ))}
                    </ul>
                  ) : (
                    'No errors or warnings reported.'
                  )}
                </AlertDescription>
              </Alert>
            ) : null}
            {validationError ? <ErrorAlert message={validationError} /> : null}
            {saveError ? <ErrorAlert message={saveError} /> : null}
          </div>
        ) : null}

        <DialogFooter className="flex-wrap gap-2">
          <Button variant="outline" onClick={onClose} disabled={saving || validating}>
            Cancel
          </Button>
          <Button variant="outline" onClick={validate} disabled={saving || validating || loading}>
            {validating ? <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" /> : null}
            Validate
          </Button>
          <Button onClick={submit} disabled={saving || loading || Boolean(loadError)}>
            {saving ? <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" /> : null}
            {policyId ? 'Save policy' : 'Create policy'}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function PolicyEvaluationDialog({
  policy,
  evaluateAll,
  onClose,
}: {
  policy: OrchestrationPolicy | null;
  evaluateAll: boolean;
  onClose: () => void;
}) {
  const open = Boolean(policy) || evaluateAll;
  const [context, setContext] = useState(DEFAULT_EVALUATION_CONTEXT);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<PolicyEvaluationResult[]>([]);

  useEffect(() => {
    if (!open) {
      setContext(DEFAULT_EVALUATION_CONTEXT);
      setError(null);
      setResults([]);
      setBusy(false);
    }
  }, [open]);

  const submit = async () => {
    setBusy(true);
    setError(null);
    setResults([]);
    try {
      let parsed: PolicyEvaluationContext;
      try {
        parsed = JSON.parse(context) as PolicyEvaluationContext;
      } catch (parseError) {
        throw new Error(`Context is not valid JSON: ${errorText(parseError)}`);
      }
      if (evaluateAll) {
        const response = await orchestrationApi.policies.evaluateAll(parsed);
        setResults(response.results ?? []);
      } else if (policy) {
        setResults([await orchestrationApi.policies.evaluate(policy.id, parsed)]);
      }
    } catch (evaluationError) {
      setError(errorText(evaluationError));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={(next) => (next ? undefined : onClose())}>
      <DialogContent className="max-w-3xl">
        <DialogHeader>
          <DialogTitle>
            {evaluateAll ? 'Evaluate all policies' : `Evaluate ${policy?.name ?? ''}`}
          </DialogTitle>
          <DialogDescription>
            The context is sent as the evaluation body; metrics, labels and attributes are read by
            the policy rules.
          </DialogDescription>
        </DialogHeader>
        <div className="grid gap-2">
          <Label htmlFor="policy-context">Context (JSON)</Label>
          <Textarea
            id="policy-context"
            className="min-h-32 font-mono text-xs"
            value={context}
            onChange={(event) => setContext(event.target.value)}
          />
        </div>
        {error ? <ErrorAlert message={error} /> : null}
        {results.length > 0 ? (
          <Table>
            <TableCaption className="sr-only">Evaluation results</TableCaption>
            <TableHeader>
              <TableRow>
                <TableHead>Policy</TableHead>
                <TableHead>Matched</TableHead>
                <TableHead>Score</TableHead>
                <TableHead>Explanation</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {results.map((result) => (
                <TableRow key={`${result.policy_id}-${result.evaluated_at}`}>
                  <TableCell className="font-mono text-xs">
                    {result.policy_name || result.policy_id}
                  </TableCell>
                  <TableCell>
                    <Badge variant={result.matched ? 'success' : 'secondary'}>
                      {result.matched ? 'matched' : 'no match'}
                    </Badge>
                    {result.errors?.length ? (
                      <Badge variant="destructive">evaluation error</Badge>
                    ) : null}
                  </TableCell>
                  <TableCell>{formatDecimal(result.score)}</TableCell>
                  <TableCell className="max-w-md text-xs">{result.explanation}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        ) : null}
        <DialogFooter>
          <Button variant="outline" onClick={onClose} disabled={busy}>
            Close
          </Button>
          <Button onClick={submit} disabled={busy}>
            {busy ? <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" /> : null}
            Evaluate
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function PoliciesSection() {
  const [policies, setPolicies] = useState<OrchestrationPolicy[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [namespace, setNamespace] = useState('');
  const [enabledFilter, setEnabledFilter] = useState('any');
  const [editorPolicyId, setEditorPolicyId] = useState<string | null>(null);
  const [editorOpen, setEditorOpen] = useState(false);
  const [evaluatePolicy, setEvaluatePolicy] = useState<OrchestrationPolicy | null>(null);
  const [evaluateAll, setEvaluateAll] = useState(false);
  const [deletePolicy, setDeletePolicy] = useState<OrchestrationPolicy | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const filter: PolicyListFilter = {};
      if (namespace.trim()) {
        filter.namespace = namespace.trim();
      }
      if (enabledFilter === 'true') {
        filter.enabled = true;
      } else if (enabledFilter === 'false') {
        filter.enabled = false;
      }
      const result = await orchestrationApi.policies.list(filter);
      setPolicies(result.policies ?? []);
    } catch (loadError) {
      setError(errorText(loadError));
    } finally {
      setLoading(false);
    }
  }, [namespace, enabledFilter]);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="space-y-4">
      {error ? <ErrorAlert message={error} onRetry={() => void load()} /> : null}

      <Card>
        <CardHeader className="flex flex-row flex-wrap items-start justify-between gap-2 space-y-0">
          <div>
            <CardTitle className="text-base">Policies</CardTitle>
            <CardDescription>
              Policies are evaluated by the orchestration engine against placement and event
              contexts.
            </CardDescription>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button variant="outline" size="sm" onClick={() => setEvaluateAll(true)}>
              <Sparkles className="mr-1 h-3 w-3" aria-hidden="true" />
              Evaluate all
            </Button>
            <Button
              size="sm"
              onClick={() => {
                setEditorPolicyId(null);
                setEditorOpen(true);
              }}
            >
              <Plus className="mr-1 h-4 w-4" aria-hidden="true" />
              New policy
            </Button>
          </div>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap items-end gap-2">
            <div className="grid w-48 gap-2">
              <Label htmlFor="policy-filter-namespace">Namespace</Label>
              <Input
                id="policy-filter-namespace"
                value={namespace}
                onChange={(event) => setNamespace(event.target.value)}
                placeholder="all namespaces"
              />
            </div>
            <div className="grid w-40 gap-2">
              <Label htmlFor="policy-filter-enabled">Enabled</Label>
              <Select value={enabledFilter} onValueChange={setEnabledFilter}>
                <SelectTrigger id="policy-filter-enabled" aria-label="Enabled filter">
                  <SelectValue placeholder="any" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="any">any</SelectItem>
                  <SelectItem value="true">enabled</SelectItem>
                  <SelectItem value="false">disabled</SelectItem>
                </SelectContent>
              </Select>
            </div>
            <Button variant="outline" onClick={() => void load()} disabled={loading}>
              <RefreshCw className="mr-1 h-3 w-3" aria-hidden="true" />
              Apply filters
            </Button>
          </div>

          {loading && policies.length === 0 ? <Skeleton className="h-32 w-full" /> : null}
          {!loading && policies.length === 0 && !error ? (
            <EmptyState
              icon={<ScrollText className="h-8 w-8" aria-hidden="true" />}
              title="No policies"
              description="Create a policy to have the engine evaluate rules against placement and events."
              action={
                <Button
                  size="sm"
                  onClick={() => {
                    setEditorPolicyId(null);
                    setEditorOpen(true);
                  }}
                >
                  <Plus className="mr-1 h-4 w-4" aria-hidden="true" />
                  New policy
                </Button>
              }
            />
          ) : null}
          {policies.length > 0 ? (
            <Table>
              <TableCaption className="sr-only">Orchestration policies</TableCaption>
              <TableHeader>
                <TableRow>
                  <TableHead>Name</TableHead>
                  <TableHead>Namespace</TableHead>
                  <TableHead>State</TableHead>
                  <TableHead>Priority</TableHead>
                  <TableHead>Rules</TableHead>
                  <TableHead>Updated</TableHead>
                  <TableHead className="text-right">Actions</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {policies.map((policy) => (
                  <TableRow key={policy.id}>
                    <TableCell>
                      <div className="font-medium">{policy.name}</div>
                      <div className="max-w-xs truncate text-xs text-muted-foreground">
                        {policy.description || policy.id}
                      </div>
                    </TableCell>
                    <TableCell>{policy.namespace}</TableCell>
                    <TableCell>
                      <EnabledBadge enabled={policy.enabled} />
                    </TableCell>
                    <TableCell>{policy.priority}</TableCell>
                    <TableCell>{policy.rules?.length ?? 0}</TableCell>
                    <TableCell>{formatTimestamp(policy.updated_at)}</TableCell>
                    <TableCell className="text-right">
                      <div className="flex flex-wrap justify-end gap-1">
                        <Button
                          variant="ghost"
                          size="sm"
                          aria-label={`Edit policy ${policy.name}`}
                          onClick={() => {
                            setEditorPolicyId(policy.id);
                            setEditorOpen(true);
                          }}
                        >
                          Edit
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          aria-label={`Evaluate policy ${policy.name}`}
                          onClick={() => setEvaluatePolicy(policy)}
                        >
                          Evaluate
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          aria-label={`Delete policy ${policy.name}`}
                          onClick={() => setDeletePolicy(policy)}
                        >
                          <Trash2 className="h-4 w-4" aria-hidden="true" />
                        </Button>
                      </div>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          ) : null}
        </CardContent>
      </Card>

      <PolicyEditorDialog
        open={editorOpen}
        policyId={editorPolicyId}
        onClose={() => setEditorOpen(false)}
        onSaved={() => {
          setEditorOpen(false);
          void load();
        }}
      />

      <PolicyEvaluationDialog
        policy={evaluatePolicy}
        evaluateAll={evaluateAll}
        onClose={() => {
          setEvaluatePolicy(null);
          setEvaluateAll(false);
        }}
      />

      <ConfirmDialog
        open={Boolean(deletePolicy)}
        title="Delete policy"
        description={`Delete policy ${deletePolicy?.name ?? ''}? It is removed from the engine immediately.`}
        confirmLabel="Delete policy"
        busyLabel="Deleting"
        onCancel={() => setDeletePolicy(null)}
        onConfirm={async () => {
          if (!deletePolicy) {
            return;
          }
          await orchestrationApi.policies.remove(deletePolicy.id);
          setDeletePolicy(null);
          await load();
        }}
      />
    </div>
  );
}

// ---------------------------------------------------------------------------
// Panel

export default function OrchestrationPanel() {
  const allowed = useRole(checkAdmin);
  const [section, setSection] = useState('overview');

  return (
    <section aria-label="Orchestration administration" className="space-y-4">
      <div>
        <h2 className="text-xl font-semibold">Orchestration</h2>
        <p className="text-sm text-muted-foreground">
          Engine status, autoscaling, healing, placement decisions and policies, read live from
          /api/orchestration.
        </p>
      </div>

      {allowed === undefined ? <Skeleton className="h-64 w-full" /> : null}

      {allowed === false ? (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <ShieldCheck className="h-4 w-4" aria-hidden="true" />
              Admin access required
            </CardTitle>
            <CardDescription>
              Orchestration routes are restricted to admin and super-admin roles. Every route is
              enforced by the server; ask an administrator if you need access.
            </CardDescription>
          </CardHeader>
          <CardContent className="flex flex-wrap gap-4 text-sm text-muted-foreground">
            <span className="flex items-center gap-1">
              <ArrowLeftRight className="h-4 w-4" aria-hidden="true" /> placement
            </span>
            <span className="flex items-center gap-1">
              <Cpu className="h-4 w-4" aria-hidden="true" /> autoscaling
            </span>
            <span className="flex items-center gap-1">
              <HeartPulse className="h-4 w-4" aria-hidden="true" /> healing
            </span>
            <span className="flex items-center gap-1">
              <ScrollText className="h-4 w-4" aria-hidden="true" /> policies
            </span>
          </CardContent>
        </Card>
      ) : null}

      {allowed === true ? (
        <Tabs value={section} onValueChange={setSection}>
          <TabsList className="flex h-auto flex-wrap justify-start">
            <TabsTrigger value="overview">Overview</TabsTrigger>
            <TabsTrigger value="autoscaling">Autoscaling</TabsTrigger>
            <TabsTrigger value="healing">Healing</TabsTrigger>
            <TabsTrigger value="placement">Placement</TabsTrigger>
            <TabsTrigger value="policies">Policies</TabsTrigger>
          </TabsList>
          <TabsContent value="overview">
            <OverviewSection onNavigate={setSection} />
          </TabsContent>
          <TabsContent value="autoscaling">
            <AutoscalingSection />
          </TabsContent>
          <TabsContent value="healing">
            <HealingSection />
          </TabsContent>
          <TabsContent value="placement">
            <PlacementSection />
          </TabsContent>
          <TabsContent value="policies">
            <PoliciesSection />
          </TabsContent>
        </Tabs>
      ) : null}
    </section>
  );
}
