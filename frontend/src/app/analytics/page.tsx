'use client';

export const dynamic = 'force-dynamic';

import { useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import { Activity, ArrowRight, HardDrive, Server, Shield } from 'lucide-react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

import AuthGuard from '@/components/auth/AuthGuard';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Progress } from '@/components/ui/progress';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { buildApiV1Url } from '@/lib/api/origin';
import { networkApi } from '@/lib/api/networks';
import { SECURITY_ADMIN_ONLY } from '@/lib/api/security';
import { useSecurityMetrics } from '@/hooks/useSecurity';
import { VOLUMES_ADMIN_ONLY, useVolumes } from '@/hooks/useVolumes';
import { useVMs } from '@/lib/api/hooks/useVMs';
import { getVMMetricsHistory, type VMMetricsHistory, type VMMetricsRange } from '@/lib/api/vms';
import { vmHistoryChartPoints } from '@/lib/metrics-chart';
import { authService } from '@/lib/auth';

const RANGES: VMMetricsRange[] = ['1h', '6h', '24h', '7d'];
const RANGE_SECONDS: Record<VMMetricsRange, number> = {
  '1h': 3600,
  '6h': 21600,
  '24h': 86400,
  '7d': 604800,
};

type MonitoringSummary = {
  currentCpuUsage: number | null;
  currentMemoryUsage: number | null;
  currentDiskUsage: number | null;
  currentNetworkUsage: number | null;
};

type HostHistoryPoint = {
  timestamp: string;
  cpuUsage: number | null;
  memoryUsage: number | null;
  diskUsage: number | null;
  networkUsage: number | null;
};

type MonitoringResponse = MonitoringSummary & {
  history?: {
    rangeSeconds: number;
    bucketSeconds: number;
    points: HostHistoryPoint[];
  };
};

function formatMetric(value: number | null | undefined, suffix = '%'): string {
  return typeof value === 'number' && Number.isFinite(value) ? `${value.toFixed(1)}${suffix}` : 'N/A';
}

function metricProgress(value: number | null | undefined): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function MetricPanel({
  title,
  value,
  description,
  progress,
  icon,
}: {
  title: string;
  value: string;
  description: string;
  progress?: number | undefined;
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
        {progress !== undefined ? <Progress value={progress} /> : null}
        <p className="text-xs text-muted-foreground">{description}</p>
      </CardContent>
    </Card>
  );
}

export default function AnalyticsPage() {
  const { items: vms, isLoading: vmsLoading } = useVMs({ limit: 100 });
  // Volumes and security are admin-only APIs; for other roles the hooks skip
  // the request and the panels say so instead of spinning.
  const { volumes, restricted: volumesRestricted, loading: volumesLoading } = useVolumes();
  const { metrics: securityMetrics, restricted: securityRestricted, loading: securityLoading } = useSecurityMetrics();
  const [monitoring, setMonitoring] = useState<MonitoringSummary | null>(null);
  const [networkCount, setNetworkCount] = useState<number | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [range, setRange] = useState<VMMetricsRange>('1h');
  const [hostHistory, setHostHistory] = useState<HostHistoryPoint[] | null>(null);
  const [selectedVmId, setSelectedVmId] = useState('');
  const [vmHistory, setVmHistory] = useState<VMMetricsHistory | null>(null);
  const [vmHistoryError, setVmHistoryError] = useState<string | null>(null);
  const [vmHistoryLoading, setVmHistoryLoading] = useState(false);

  useEffect(() => {
    let cancelled = false;

    networkApi
      .listNetworks()
      .catch(() => [])
      .then((networks) => {
        if (!cancelled) setNetworkCount(Array.isArray(networks) ? networks.length : 0);
      });

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    setHostHistory(null);

    async function loadMetrics() {
      try {
        const token = authService.getToken();
        const metricsResponse = await fetch(
          buildApiV1Url(`/monitoring/metrics?timeRange=${RANGE_SECONDS[range]}`),
          token ? { headers: { Authorization: `Bearer ${token}` } } : {},
        );

        if (!metricsResponse.ok) {
          throw new Error(`Monitoring request failed with ${metricsResponse.status}`);
        }

        const payload = (await metricsResponse.json()) as MonitoringResponse;
        if (!cancelled) {
          setMonitoring({
            currentCpuUsage: payload.currentCpuUsage,
            currentMemoryUsage: payload.currentMemoryUsage,
            currentDiskUsage: payload.currentDiskUsage,
            currentNetworkUsage: payload.currentNetworkUsage,
          });
          setHostHistory(payload.history?.points ?? []);
          setLoadError(null);
        }
      } catch (requestError) {
        if (!cancelled) {
          setLoadError(
            requestError instanceof Error
              ? requestError.message
              : 'Failed to load the operational analytics summary.',
          );
        }
      }
    }

    void loadMetrics();
    return () => {
      cancelled = true;
    };
  }, [range]);

  const activeVmId = vms.length === 0 ? '' : selectedVmId || vms[0]?.id || '';

  useEffect(() => {
    if (!activeVmId) {
      setVmHistory(null);
      setVmHistoryError(null);
      setVmHistoryLoading(false);
      return;
    }
    let cancelled = false;
    setVmHistoryLoading(true);
    setVmHistoryError(null);
    setVmHistory(null);
    getVMMetricsHistory(activeVmId, range)
      .then((history) => {
        if (cancelled) return;
        setVmHistory(history ?? null);
        setVmHistoryLoading(false);
      })
      .catch((err) => {
        if (cancelled) return;
        setVmHistoryError(err instanceof Error ? err.message : String(err));
        setVmHistoryLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeVmId, range]);

  const vmSummary = useMemo(() => ({
    total: vms.length,
    running: vms.filter((vm) => vm.state === 'running').length,
    stopped: vms.filter((vm) => vm.state === 'stopped').length,
  }), [vms]);

  const storageSummary = useMemo(() => ({
    totalVolumes: volumes.length,
    totalProvisioned: volumes.reduce((sum, volume) => sum + volume.size, 0),
  }), [volumes]);

  const hostChartData = useMemo(
    () =>
      (hostHistory ?? []).map((p) => ({
        time: Date.parse(p.timestamp),
        cpu: p.cpuUsage,
        memory: p.memoryUsage,
        disk: p.diskUsage,
        network: p.networkUsage,
      })),
    [hostHistory],
  );

  const hostHasSamples =
    hostHistory !== null &&
    hostHistory.some(
      (p) =>
        p.cpuUsage !== null ||
        p.memoryUsage !== null ||
        p.diskUsage !== null ||
        p.networkUsage !== null,
    );

  const tickFormatter = (time: number) =>
    range === '7d'
      ? new Date(time).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
      : new Date(time).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });

  return (
    <AuthGuard>
      <div className="container mx-auto space-y-6 p-6">
        <div className="flex flex-col gap-2 md:flex-row md:items-end md:justify-between">
          <div>
            <h1 className="text-3xl font-bold">Analytics</h1>
            <p className="text-muted-foreground">
              Current-state operational analytics composed from live canonical APIs only.
            </p>
          </div>
          <Badge variant="outline">Read Only</Badge>
        </div>

        {loadError ? (
          <Alert variant="destructive">
            <AlertTitle>Analytics load failed</AlertTitle>
            <AlertDescription>{loadError}</AlertDescription>
          </Alert>
        ) : null}

        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          <MetricPanel
            title="CPU"
            value={monitoring ? formatMetric(monitoring.currentCpuUsage) : vmsLoading ? '…' : 'n/a'}
            description="Live aggregate CPU usage from `/api/v1/monitoring/metrics`."
            progress={metricProgress(monitoring?.currentCpuUsage)}
            icon={<Activity className="h-4 w-4 text-muted-foreground" />}
          />
          <MetricPanel
            title="Memory"
            value={monitoring ? formatMetric(monitoring.currentMemoryUsage) : '…'}
            description="Current memory allocation on the canonical monitoring surface."
            progress={metricProgress(monitoring?.currentMemoryUsage)}
            icon={<Server className="h-4 w-4 text-muted-foreground" />}
          />
          <MetricPanel
            title="Storage"
            value={volumesRestricted ? 'Admins only' : volumesLoading ? '…' : `${storageSummary.totalVolumes} volumes`}
            description={
              volumesRestricted ? VOLUMES_ADMIN_ONLY : `${storageSummary.totalProvisioned.toLocaleString()} GiB provisioned.`
            }
            icon={<HardDrive className="h-4 w-4 text-muted-foreground" />}
          />
          <MetricPanel
            title="Security"
            value={
              securityRestricted
                ? 'Admins only'
                : securityMetrics
                  ? `${securityMetrics.securityScore}%`
                  : securityLoading
                    ? '…'
                    : 'N/A'
            }
            description={
              securityRestricted
                ? SECURITY_ADMIN_ONLY
                : securityMetrics
                  ? `${securityMetrics.activeThreats} active threats.`
                  : securityLoading
                    ? 'Loading live security posture.'
                    : 'Security posture is unavailable.'
            }
            progress={securityMetrics?.complianceScore}
            icon={<Shield className="h-4 w-4 text-muted-foreground" />}
          />
        </div>

        <div role="group" aria-label="History range" className="flex gap-1">
          {RANGES.map((value) => (
            <Button
              key={value}
              type="button"
              size="sm"
              variant={value === range ? 'default' : 'outline'}
              aria-pressed={value === range}
              onClick={() => setRange(value)}
            >
              {value}
            </Button>
          ))}
        </div>

        <Card>
          <CardHeader>
            <CardTitle>Host metric history</CardTitle>
            <CardDescription>
              From node_metrics: CPU, memory and disk in percent, network in MiB/s (rx+tx). Missing
              buckets are gaps.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {hostHistory === null ? (
              <p className="text-sm text-muted-foreground">Loading host metric history…</p>
            ) : !hostHasSamples ? (
              <p className="text-sm text-muted-foreground">
                No host metric samples were recorded in the last {range}.
              </p>
            ) : (
              <>
                <div role="img" aria-label={`Host CPU, memory and disk usage over the last ${range}`}>
                  <ResponsiveContainer width="100%" height={180}>
                    <LineChart data={hostChartData} margin={{ top: 8, right: 8, bottom: 0, left: -16 }}>
                      <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                      <XAxis
                        dataKey="time"
                        type="number"
                        domain={['dataMin', 'dataMax']}
                        tickFormatter={tickFormatter}
                        tick={{ fontSize: 10 }}
                      />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 10 }} unit="%" />
                      <Tooltip
                        labelFormatter={(time) => new Date(Number(time)).toLocaleString()}
                        formatter={(value) => `${Number(value).toFixed(1)}%`}
                      />
                      <Line
                        type="monotone"
                        dataKey="cpu"
                        name="CPU"
                        stroke="#2563eb"
                        dot={{ r: 1 }}
                        isAnimationActive={false}
                      />
                      <Line
                        type="monotone"
                        dataKey="memory"
                        name="Memory"
                        stroke="#16a34a"
                        dot={{ r: 1 }}
                        isAnimationActive={false}
                      />
                      <Line
                        type="monotone"
                        dataKey="disk"
                        name="Disk"
                        stroke="#d97706"
                        dot={{ r: 1 }}
                        isAnimationActive={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                <div role="img" aria-label={`Host network usage over the last ${range}`}>
                  <ResponsiveContainer width="100%" height={140}>
                    <LineChart data={hostChartData} margin={{ top: 8, right: 8, bottom: 0, left: -16 }}>
                      <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                      <XAxis
                        dataKey="time"
                        type="number"
                        domain={['dataMin', 'dataMax']}
                        tickFormatter={tickFormatter}
                        tick={{ fontSize: 10 }}
                      />
                      <YAxis tick={{ fontSize: 10 }} unit="MiB/s" />
                      <Tooltip
                        labelFormatter={(time) => new Date(Number(time)).toLocaleString()}
                        formatter={(value) => `${Number(value).toFixed(1)} MiB/s`}
                      />
                      <Line
                        type="monotone"
                        dataKey="network"
                        name="Network"
                        stroke="#9333ea"
                        dot={{ r: 1 }}
                        isAnimationActive={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>VM metric history</CardTitle>
            <CardDescription>
              From vm_metrics: CPU and memory in percent, averaged into bins. Missing bins are gaps.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {vms.length === 0 ? (
              <p className="text-sm text-muted-foreground">No virtual machines are available to chart.</p>
            ) : (
              <>
                <Select value={activeVmId} onValueChange={setSelectedVmId}>
                  <SelectTrigger aria-label="Virtual machine">
                    <SelectValue placeholder="Select a VM" />
                  </SelectTrigger>
                  <SelectContent>
                    {vms.map((vm) => (
                      <SelectItem key={vm.id} value={vm.id}>
                        {vm.name}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                {vmHistoryError ? (
                  <Alert variant="destructive">
                    <AlertDescription>VM metrics history could not be loaded: {vmHistoryError}</AlertDescription>
                  </Alert>
                ) : vmHistoryLoading || vmHistory === null || vmHistory.range !== range ? (
                  <p className="text-sm text-muted-foreground">Loading VM metric history…</p>
                ) : vmHistory.points.length === 0 ? (
                  <p className="text-sm text-muted-foreground">
                    No samples were recorded for this VM in the last {range}.
                  </p>
                ) : (
                  <div role="img" aria-label={`CPU and memory usage over the last ${range}`}>
                    <ResponsiveContainer width="100%" height={180}>
                      <LineChart
                        data={vmHistoryChartPoints(vmHistory)}
                        margin={{ top: 8, right: 8, bottom: 0, left: -16 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                        <XAxis
                          dataKey="time"
                          type="number"
                          domain={['dataMin', 'dataMax']}
                          tickFormatter={tickFormatter}
                          tick={{ fontSize: 10 }}
                        />
                        <YAxis domain={[0, 100]} tick={{ fontSize: 10 }} unit="%" />
                        <Tooltip
                          labelFormatter={(time) => new Date(Number(time)).toLocaleString()}
                          formatter={(value) => `${Number(value).toFixed(1)}%`}
                        />
                        <Line
                          type="monotone"
                          dataKey="cpu"
                          name="CPU"
                          stroke="#2563eb"
                          dot={{ r: 1 }}
                          isAnimationActive={false}
                        />
                        <Line
                          type="monotone"
                          dataKey="memory"
                          name="Memory"
                          stroke="#16a34a"
                          dot={{ r: 1 }}
                          isAnimationActive={false}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                )}
              </>
            )}
          </CardContent>
        </Card>

        <div className="grid gap-4 lg:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle>Operational Snapshot</CardTitle>
              <CardDescription>Raw current-state counts pulled from the active release surfaces.</CardDescription>
            </CardHeader>
            <CardContent className="grid gap-4 sm:grid-cols-2">
              <div className="rounded-lg border p-4">
                <div className="text-sm text-muted-foreground">Virtual machines</div>
                <div className="mt-2 text-2xl font-semibold">{vmSummary.total}</div>
                <div className="mt-2 text-sm text-muted-foreground">{vmSummary.running} running / {vmSummary.stopped} stopped</div>
              </div>
              <div className="rounded-lg border p-4">
                <div className="text-sm text-muted-foreground">Networks</div>
                <div className="mt-2 text-2xl font-semibold">{networkCount ?? '…'}</div>
                <div className="mt-2 text-sm text-muted-foreground">Minimal live inventory only</div>
              </div>
              <div className="rounded-lg border p-4">
                <div className="text-sm text-muted-foreground">Disk usage</div>
                <div className="mt-2 text-2xl font-semibold">
                  {monitoring ? formatMetric(monitoring.currentDiskUsage) : '…'}
                </div>
              </div>
              <div className="rounded-lg border p-4">
                <div className="text-sm text-muted-foreground">Network usage</div>
                <div className="mt-2 text-2xl font-semibold">
                  {monitoring ? formatMetric(monitoring.currentNetworkUsage, '') : '…'}
                </div>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Next Actions</CardTitle>
              <CardDescription>Use dedicated pages for deeper operational detail and mutations.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              {[
                { href: '/monitoring', label: 'Open Monitoring', note: 'Investigate live metrics, alerts, and VM telemetry.' },
                { href: '/storage', label: 'Open Storage', note: 'Manage the volume-only GraphQL release surface.' },
                { href: '/security', label: 'Open Security', note: 'Review compliance and active security events.' },
                { href: '/network', label: 'Open Network', note: 'Inspect network inventory and VM interfaces.' },
              ].map((entry) => (
                <Link
                  key={entry.href}
                  href={entry.href}
                  className="flex items-center justify-between rounded-lg border p-4 transition-colors hover:bg-muted/40"
                >
                  <div>
                    <div className="font-medium">{entry.label}</div>
                    <div className="text-sm text-muted-foreground">{entry.note}</div>
                  </div>
                  <ArrowRight className="h-4 w-4 text-muted-foreground" />
                </Link>
              ))}
            </CardContent>
          </Card>
        </div>
      </div>
    </AuthGuard>
  );
}
