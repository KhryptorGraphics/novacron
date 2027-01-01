'use client';

import Link from 'next/link';
import { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  ArrowRight,
  Database,
  LogOut,
  HardDrive,
  Network,
  Receipt,
  Server,
  Settings,
  Shield,
  Store,
  Users,
} from 'lucide-react';

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { ThemeToggle } from '@/components/theme/theme-toggle';
import { useAuth } from '@/hooks/useAuth';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Progress } from '@/components/ui/progress';
import { buildApiV1Url } from '@/lib/api/origin';
import { adminApi } from '@/lib/api/admin';
import { networkApi } from '@/lib/api/networks';
import { SECURITY_ADMIN_ONLY } from '@/lib/api/security';
import { useSecurityMetrics } from '@/hooks/useSecurity';
import { VOLUMES_ADMIN_ONLY, useVolumes } from '@/hooks/useVolumes';
import { useVMs } from '@/lib/api/hooks/useVMs';
import { authService } from '@/lib/auth';
import { isAdminRole, useRole } from '@/lib/roles';

// Shown on tiles whose API only admins may read (the server answers 403 to
// everyone else, so the dashboard does not ask).
const ADMINS_ONLY = 'Admins only';
const USERS_ADMIN_ONLY = 'User management is limited to administrators.';

type MonitoringSummary = {
  currentCpuUsage: number | null;
  currentMemoryUsage: number | null;
  currentDiskUsage: number | null;
  currentNetworkUsage: number | null;
};

function formatMetric(value: number | null | undefined, suffix = '%'): string {
  return typeof value === 'number' && Number.isFinite(value) ? `${value.toFixed(1)}${suffix}` : 'N/A';
}

function metricProgress(value: number | null | undefined): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function OverviewCard({
  title,
  value,
  description,
  icon,
}: {
  title: string;
  value: string;
  description: string;
  icon: React.ReactNode;
}) {
  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
        <CardTitle className="text-sm font-medium">{title}</CardTitle>
        {icon}
      </CardHeader>
      <CardContent>
        <div className="text-2xl font-semibold">{value}</div>
        <p className="text-xs text-muted-foreground">{description}</p>
      </CardContent>
    </Card>
  );
}

export default function UnifiedDashboard() {
  const { logout } = useAuth();
  const { items: vms, isLoading: vmsLoading, error: vmsError } = useVMs({ limit: 100 });
  // undefined until mounted: the signed-in user is not visible to the server render.
  const isAdmin = useRole(isAdminRole);
  const { volumes, restricted: volumesRestricted, loading: volumesLoading, error: volumesError } = useVolumes();
  const {
    metrics: securityMetrics,
    restricted: securityRestricted,
    loading: securityLoading,
    error: securityError,
  } = useSecurityMetrics();
  const [monitoring, setMonitoring] = useState<MonitoringSummary | null>(null);
  const [monitoringError, setMonitoringError] = useState<string | null>(null);
  const [networkCount, setNetworkCount] = useState<number | null>(null);
  const [userCount, setUserCount] = useState<number | null>(null);
  const [networksLoaded, setNetworksLoaded] = useState(false);
  const [usersLoaded, setUsersLoaded] = useState(false);

  useEffect(() => {
    let cancelled = false;

    async function loadMonitoring() {
      try {
        const token = authService.getToken();
        const metricsResponse = await fetch(
          buildApiV1Url('/monitoring/metrics'),
          token ? { headers: { Authorization: `Bearer ${token}` } } : {},
        );
        if (!metricsResponse.ok) {
          throw new Error(`Monitoring request failed with ${metricsResponse.status}`);
        }
        const metricsPayload = (await metricsResponse.json()) as MonitoringSummary;
        if (!cancelled) {
          setMonitoring(metricsPayload);
        }
      } catch (requestError) {
        if (!cancelled) {
          setMonitoringError(
            requestError instanceof Error
              ? requestError.message
              : 'Failed to load canonical monitoring overview.',
          );
        }
      }
    }

    // Each tile loads on its own so one failing API does not leave the others
    // waiting; a failed count shows "N/A" rather than a spinner.
    async function loadNetworks() {
      const networks = await networkApi.listNetworks().catch(() => null);
      if (!cancelled) {
        setNetworkCount(Array.isArray(networks) ? networks.length : null);
        setNetworksLoaded(true);
      }
    }

    void loadMonitoring();
    void loadNetworks();
    return () => {
      cancelled = true;
    };
  }, []);

  // /api/admin/users is admin-only: ask only once the role is known to allow it.
  useEffect(() => {
    if (isAdmin !== true) {
      return undefined;
    }
    let cancelled = false;
    void adminApi.users
      .list({ page: 1, page_size: 1 })
      .catch(() => null)
      .then((users) => {
        if (!cancelled) {
          setUserCount(typeof users?.total === 'number' ? users.total : null);
          setUsersLoaded(true);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [isAdmin]);

  const vmSummary = useMemo(() => {
    const total = vms.length;
    const running = vms.filter((vm) => vm.state === 'running').length;
    const stopped = vms.filter((vm) => vm.state === 'stopped').length;
    return { total, running, stopped };
  }, [vms]);

  const storageSummary = useMemo(() => {
    const provisioned = volumes.reduce((sum, volume) => sum + volume.size, 0);
    return {
      total: volumes.length,
      provisioned,
    };
  }, [volumes]);

  const statusNotes = [
    vmsError instanceof Error ? `VMs: ${vmsError.message}` : null,
    volumesError && !volumesRestricted ? `Storage: ${volumesError}` : null,
    securityError ? `Security: ${securityError}` : null,
    monitoringError ? `Monitoring: ${monitoringError}` : null,
  ].filter(Boolean) as string[];

  const quickLinks = [
    { href: '/vms', label: 'Virtual Machines', description: 'Manage live VM inventory and actions', icon: Server },
    { href: '/monitoring', label: 'Monitoring', description: 'Inspect canonical metrics, alerts, and VM telemetry', icon: Activity },
    { href: '/storage', label: 'Storage', description: 'Use the volume-only GraphQL release surface', icon: HardDrive },
    { href: '/security', label: 'Security', description: 'Review live security posture and compliance', icon: Shield },
    { href: '/users', label: 'Users', description: 'Admin user management on the canonical `/api/admin/users*` surface', icon: Users },
    { href: '/network', label: 'Network', description: 'Bridge networks and VM interfaces', icon: Network },
    { href: '/fabric', label: 'Fabric', description: 'Peer fabric: nodes, compute jobs, and admitted transfers', icon: Network },
    { href: '/marketplace', label: 'Marketplace', description: 'Rent capacity from fabric operators or sell your own', icon: Store },
    { href: '/billing', label: 'Billing', description: 'Metered usage, invoices and payments', icon: Receipt },
    { href: '/analytics', label: 'Analytics', description: 'Current-state operational analytics without fabricated trends', icon: Database },
    { href: '/settings', label: 'Settings', description: 'Account and security preferences only', icon: Settings },
  ];

  return (
    <div className="space-y-6 p-6">
      <div className="flex flex-col gap-2 md:flex-row md:items-end md:justify-between">
        <div>
          <h1 className="text-3xl font-bold">Dashboard</h1>
          <p className="text-muted-foreground">
            Live operational overview for the release-candidate surface.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Badge variant="outline">No Mock Data</Badge>
          <ThemeToggle />
          <Button variant="outline" onClick={() => void logout()}>
            <LogOut className="mr-2 h-4 w-4" aria-hidden="true" />
            Sign out
          </Button>
        </div>
      </div>

      {statusNotes.length > 0 && (
        <Alert>
          <AlertTitle>Some overview tiles are partially unavailable</AlertTitle>
          <AlertDescription>{statusNotes.join(' ')}</AlertDescription>
        </Alert>
      )}

      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
        <OverviewCard
          title="Virtual Machines"
          value={vmsLoading ? '…' : String(vmSummary.total)}
          description={`${vmSummary.running} running, ${vmSummary.stopped} stopped`}
          icon={<Server className="h-4 w-4 text-muted-foreground" />}
        />
        <OverviewCard
          title="Monitoring"
          value={monitoring ? `${formatMetric(monitoring.currentCpuUsage)} CPU` : monitoringError ? 'N/A' : '…'}
          description={
            monitoring
              ? `${formatMetric(monitoring.currentMemoryUsage)} memory in use`
              : monitoringError
                ? 'Monitoring metrics are unavailable.'
                : 'Loading canonical metrics'
          }
          icon={<Activity className="h-4 w-4 text-muted-foreground" />}
        />
        <OverviewCard
          title="Storage"
          value={volumesRestricted ? ADMINS_ONLY : volumesLoading ? '…' : `${storageSummary.total} volumes`}
          description={
            volumesRestricted ? VOLUMES_ADMIN_ONLY : `${storageSummary.provisioned.toLocaleString()} GiB provisioned`
          }
          icon={<HardDrive className="h-4 w-4 text-muted-foreground" />}
        />
        <OverviewCard
          title="Security"
          value={
            securityRestricted
              ? ADMINS_ONLY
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
                ? `${securityMetrics.activeThreats} active threats, ${securityMetrics.complianceScore}% compliance`
                : securityLoading
                  ? 'Loading security posture'
                  : 'Security posture is unavailable.'
          }
          icon={<Shield className="h-4 w-4 text-muted-foreground" />}
        />
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Live Signals</CardTitle>
            <CardDescription>Current-state summaries collected from the canonical APIs.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <div className="flex items-center justify-between text-sm">
                <span>CPU usage</span>
                <span>{monitoring ? formatMetric(monitoring.currentCpuUsage) : monitoringError ? 'N/A' : 'Loading…'}</span>
              </div>
              <Progress value={metricProgress(monitoring?.currentCpuUsage)} />
            </div>
            <div className="space-y-2">
              <div className="flex items-center justify-between text-sm">
                <span>Memory usage</span>
                <span>{monitoring ? formatMetric(monitoring.currentMemoryUsage) : monitoringError ? 'N/A' : 'Loading…'}</span>
              </div>
              <Progress value={metricProgress(monitoring?.currentMemoryUsage)} />
            </div>
            <div className="grid gap-3 md:grid-cols-2">
              <div className="rounded-lg border p-4">
                <div className="text-sm font-medium text-muted-foreground">Networks</div>
                <div className="mt-2 text-2xl font-semibold">{networkCount ?? (networksLoaded ? 'N/A' : '…')}</div>
              </div>
              <div className="rounded-lg border p-4">
                <div className="text-sm font-medium text-muted-foreground">Users</div>
                {isAdmin !== false ? (
                  <div className="mt-2 text-2xl font-semibold">{userCount ?? (usersLoaded ? 'N/A' : '…')}</div>
                ) : (
                  <>
                    <div className="mt-2 text-2xl font-semibold">{ADMINS_ONLY}</div>
                    <p className="mt-1 text-xs text-muted-foreground">{USERS_ADMIN_ONLY}</p>
                  </>
                )}
              </div>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Operational Notes</CardTitle>
            <CardDescription>The release dashboard is a launchpad, not a fake multi-tab control center.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3 text-sm text-muted-foreground">
            <p>Analytics charts the host and per-VM metrics history the server records (node_metrics and vm_metrics, up to 7 days).</p>
            <p>Storage is volume-only on the routed release path.</p>
            <p>Networks are host bridges: administrators create and delete them, and VM interfaces attach to them.</p>
            <p>Settings are narrowed to account and security preferences instead of global system configuration.</p>
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Quick Links</CardTitle>
          <CardDescription>Use the dedicated routed pages for deeper actions and detail.</CardDescription>
        </CardHeader>
        <CardContent className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
          {quickLinks.map((link) => {
            const Icon = link.icon;
            return (
              <Link
                key={link.href}
                href={link.href}
                className="group rounded-lg border p-4 transition-colors hover:border-primary hover:bg-muted/40"
              >
                <div className="flex items-start justify-between">
                  <Icon className="h-5 w-5 text-muted-foreground" />
                  <ArrowRight className="h-4 w-4 text-muted-foreground transition-transform group-hover:translate-x-1" />
                </div>
                <div className="mt-4 space-y-1">
                  <div className="font-medium">{link.label}</div>
                  <p className="text-sm text-muted-foreground">{link.description}</p>
                </div>
              </Link>
            );
          })}
        </CardContent>
      </Card>
    </div>
  );
}
