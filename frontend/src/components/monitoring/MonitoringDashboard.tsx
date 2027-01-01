'use client';

import React, { useState, useEffect } from 'react';
import Link from 'next/link';
import { useQuery } from '@tanstack/react-query';
import useWebSocket from 'react-use-websocket';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  Title,
  Tooltip,
  Legend,
} from 'chart.js';
import { Line, Bar } from 'react-chartjs-2';
import { format } from 'date-fns';
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle
} from '@/components/ui/card';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Badge } from '@/components/ui/badge';
import { Progress } from '@/components/ui/progress';
import { Button } from '@/components/ui/button';
import {
  AlertCircle,
  AlertTriangle,
  Clock,
  HardDrive,
  Info,
  RefreshCw,
  Server,
  Cpu,
  MemoryStick,
  Network,
  Database
} from 'lucide-react';
import { useToast } from '@/components/ui/use-toast';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import {
  Table,
  TableBody,
  TableCaption,
  TableCell,
  TableHead,
  TableHeader,
  TableRow
} from '@/components/ui/table';

import { buildApiV1Url, buildWebSocketUrls } from '@/lib/api/origin';
import { authService } from '@/lib/auth';
import { isOperatorRole, useRole } from '@/lib/roles';

// Register Chart.js components
ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  Title,
  Tooltip,
  Legend
);

// Types
export interface Metric {
  name: string;
  value: number;
  timestamp: string;
  tags: Record<string, string>;
}

export interface Alert {
  id: string;
  name: string;
  description: string;
  severity: 'info' | 'warning' | 'error' | 'critical';
  status: 'firing' | 'resolved' | 'acknowledged';
  startTime: string;
  endTime?: string;
  labels: Record<string, string>;
  value: number;
  resource: string;
}

// One entry of GET /monitoring/alerts as the server stores it.
interface StoredAlert {
  id: string;
  type: string;
  data?: Record<string, unknown>;
  timestamp: string;
  acknowledged?: boolean;
}

// Server severities (critical/high/medium/low) onto the dashboard's scale.
const SEVERITY_MAP: Record<string, Alert['severity']> = {
  critical: 'critical',
  high: 'error',
  error: 'error',
  medium: 'warning',
  warning: 'warning',
  low: 'info',
  info: 'info',
};

const toDashboardAlert = (stored: StoredAlert): Alert => {
  const data = stored.data ?? {};
  const text = (key: string) => (typeof data[key] === 'string' ? (data[key] as string) : '');
  let status: Alert['status'] = 'firing';
  if (text('status') === 'resolved') {
    status = 'resolved';
  } else if (stored.acknowledged) {
    status = 'acknowledged';
  }
  const source = text('source');
  return {
    id: stored.id,
    name: text('title') || stored.type,
    description: text('description'),
    severity: SEVERITY_MAP[text('severity').toLowerCase()] ?? 'info',
    status,
    startTime: stored.timestamp,
    labels: source ? { source } : {},
    value: 0,
    resource: source,
  };
};

const authHeaders = (): Record<string, string> => {
  const token = authService.getToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
};

// The API answers failures with {"error": "..."}; prefer that message.
const failureMessage = async (response: Response): Promise<string> => {
  const body = await response.text();
  try {
    const parsed = JSON.parse(body) as { error?: unknown };
    if (typeof parsed.error === 'string' && parsed.error) {
      return parsed.error;
    }
  } catch {
    // Non-JSON body: fall through.
  }
  return body || `HTTP ${response.status}`;
};

// One VM of GET /monitoring/vms.
export interface VMMetrics {
  vmId: string;
  name: string;
  status: string;
  // Percent; absent when the node has no sample for the VM.
  cpuUsage?: number | undefined;
  memoryUsage?: number | undefined;
}

// One bucket of GET /monitoring/metrics?timeRange=: this node's averages,
// null where nothing was measured. Network is MiB/s, the rest percent.
interface MetricPoint {
  timestamp: string;
  cpuUsage: number | null;
  memoryUsage: number | null;
  diskUsage: number | null;
  networkUsage: number | null;
}

type MetricKey = Exclude<keyof MetricPoint, 'timestamp'>;

interface TimeRangeOption {
  label: string;
  value: string;
  seconds: number;
}

const TIME_RANGES: TimeRangeOption[] = [
  { label: 'Last 15 minutes', value: '15m', seconds: 15 * 60 },
  { label: 'Last hour', value: '1h', seconds: 60 * 60 },
  { label: 'Last 6 hours', value: '6h', seconds: 6 * 60 * 60 },
  { label: 'Last 24 hours', value: '24h', seconds: 24 * 60 * 60 },
  { label: 'Last 7 days', value: '7d', seconds: 7 * 24 * 60 * 60 },
];

// The largest page GET /monitoring/vms serves.
const VM_PAGE_SIZE = 1000;

const TIMELINE_BUCKETS = 12;

const TIMELINE_SERIES: { severity: Alert['severity']; label: string; color: string }[] = [
  { severity: 'critical', label: 'Critical', color: 'rgba(220, 38, 38, 0.8)' },
  { severity: 'error', label: 'Error', color: 'rgba(234, 88, 12, 0.8)' },
  { severity: 'warning', label: 'Warning', color: 'rgba(245, 158, 11, 0.8)' },
  { severity: 'info', label: 'Info', color: 'rgba(59, 130, 246, 0.8)' },
];

// Helper functions

// Alerts raised in the last rangeSeconds, counted per severity in equal
// intervals. A "resolved" entry ends an earlier alert, so it is not counted.
const alertTimeline = (alerts: Alert[], rangeSeconds: number, now: number, timeFormat: string) => {
  const width = (rangeSeconds * 1000) / TIMELINE_BUCKETS;
  const start = now - rangeSeconds * 1000;
  const raised = alerts.filter((a) => a.status !== 'resolved');
  return {
    labels: Array.from({ length: TIMELINE_BUCKETS }, (_, i) => format(new Date(start + i * width), timeFormat)),
    datasets: TIMELINE_SERIES.map(({ severity, label, color }) => {
      const data = new Array<number>(TIMELINE_BUCKETS).fill(0);
      for (const alert of raised) {
        if (alert.severity !== severity) continue;
        const at = Date.parse(alert.startTime);
        if (at < start) continue;
        // The browser clock may run behind the server's: count into "now".
        const i = Math.min(Math.floor((at - start) / width), TIMELINE_BUCKETS - 1);
        data[i] = (data[i] ?? 0) + 1;
      }
      return { label, data, backgroundColor: color };
    }),
  };
};

// Reads every page of GET /monitoring/vms, so that the counts, the averages
// and the table cover all VMs. A VM created between two pages shifts the
// offsets, so rows are keyed by id.
const fetchMonitoringVMs = async (): Promise<VMMetrics[]> => {
  const byId = new Map<string, VMMetrics>();
  let offset = 0;
  let more = true;
  while (more) {
    const response = await fetch(buildApiV1Url(`/monitoring/vms?limit=${VM_PAGE_SIZE}&offset=${offset}`), {
      headers: authHeaders(),
    });
    if (!response.ok) {
      throw new Error('Failed to fetch VM metrics');
    }
    const page = (await response.json()) as { vms: VMMetrics[]; has_more: boolean };
    for (const vm of page.vms) {
      // Only running VMs are sampled, so another VM's values are from an
      // earlier run.
      byId.set(vm.vmId, vm.status === 'running' ? vm : { vmId: vm.vmId, name: vm.name, status: vm.status });
    }
    offset += page.vms.length;
    more = page.has_more && page.vms.length > 0;
  }
  return Array.from(byId.values());
};

const average = (values: (number | undefined)[]): number | null => {
  const present = values.filter((v): v is number => typeof v === 'number');
  return present.length > 0 ? present.reduce((sum, v) => sum + v, 0) / present.length : null;
};

const formatPercentage = (value: number | null | undefined): string => {
  return typeof value === 'number' && Number.isFinite(value) ? `${Math.round(value)}%` : 'N/A';
};

const getSeverityColor = (severity: Alert['severity']): string => {
  switch (severity) {
    case 'critical': return 'text-red-600 bg-red-100 dark:bg-red-900/20 dark:text-red-400';
    case 'error': return 'text-orange-600 bg-orange-100 dark:bg-orange-900/20 dark:text-orange-400';
    case 'warning': return 'text-amber-600 bg-amber-100 dark:bg-amber-900/20 dark:text-amber-400';
    case 'info': return 'text-blue-600 bg-blue-100 dark:bg-blue-900/20 dark:text-blue-400';
    default: return 'text-gray-600 bg-gray-100 dark:bg-gray-800 dark:text-gray-400';
  }
};

const getSeverityIcon = (severity: Alert['severity']) => {
  switch (severity) {
    case 'critical': return <AlertCircle className="h-4 w-4" />;
    case 'error': return <AlertCircle className="h-4 w-4" />;
    case 'warning': return <AlertTriangle className="h-4 w-4" />;
    case 'info': return <Info className="h-4 w-4" />;
    default: return <Info className="h-4 w-4" />;
  }
};

const getStatusColor = (status: Alert['status']): string => {
  switch (status) {
    case 'firing': return 'text-red-600 bg-red-100 dark:bg-red-900/20 dark:text-red-400';
    case 'acknowledged': return 'text-blue-600 bg-blue-100 dark:bg-blue-900/20 dark:text-blue-400';
    case 'resolved': return 'text-green-600 bg-green-100 dark:bg-green-900/20 dark:text-green-400';
    default: return 'text-gray-600 bg-gray-100 dark:bg-gray-800 dark:text-gray-400';
  }
};

const getVmStatusColor = (status: VMMetrics['status']): string => {
  switch (status) {
    case 'running': return 'text-green-600 bg-green-100 dark:bg-green-900/20 dark:text-green-400';
    case 'stopped': return 'text-amber-600 bg-amber-100 dark:bg-amber-900/20 dark:text-amber-400';
    case 'error': return 'text-red-600 bg-red-100 dark:bg-red-900/20 dark:text-red-400';
    default: return 'text-gray-600 bg-gray-100 dark:bg-gray-800 dark:text-gray-400';
  }
};

// Components
const MetricCard: React.FC<{
  title: string;
  value: string | number;
  icon: React.ReactNode;
  sparklineData?: number[];
}> = ({ title, value, icon, sparklineData }) => {
  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
        <CardTitle className="text-sm font-medium">{title}</CardTitle>
        <div className="h-4 w-4 text-muted-foreground">{icon}</div>
      </CardHeader>
      <CardContent>
        <div className="text-2xl font-bold">{value}</div>
        {sparklineData && sparklineData.length > 0 && (
          <div className="h-10 mt-2">
            <Line
              data={{
                labels: sparklineData.map((_, _i) => ''),
                datasets: [
                  {
                    data: sparklineData,
                    borderColor: 'rgba(59, 130, 246, 0.8)',
                    backgroundColor: 'rgba(59, 130, 246, 0.1)',
                    borderWidth: 2,
                    pointRadius: 0,
                    tension: 0.4,
                    fill: true,
                  },
                ],
              }}
              options={{
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                  legend: {
                    display: false,
                  },
                  tooltip: {
                    enabled: false,
                  },
                },
                scales: {
                  x: {
                    display: false,
                  },
                  y: {
                    display: false,
                    min: Math.min(...sparklineData) * 0.8,
                    max: Math.max(...sparklineData) * 1.2,
                  },
                },
              }}
            />
          </div>
        )}
      </CardContent>
    </Card>
  );
};

// onAcknowledge is omitted for roles that may not acknowledge (the route needs
// the operator role), which hides the button.
const AlertItem: React.FC<{ alert: Alert; onAcknowledge?: ((id: string) => void) | undefined }> = ({ 
  alert, 
  onAcknowledge 
}) => {
  return (
    <div className={`p-4 rounded-lg mb-3 ${getSeverityColor(alert.severity)}`}>
      <div className="flex items-start">
        <div className="flex-shrink-0 mt-0.5">
          {getSeverityIcon(alert.severity)}
        </div>
        <div className="ml-3 flex-1">
          <h3 className="text-sm font-medium">{alert.name}</h3>
          <div className="mt-1 text-sm">
            <p>{alert.description}</p>
          </div>
          <div className="mt-2 flex justify-between items-center">
            <div className="flex space-x-2 text-xs">
              <Badge variant="outline" className={getStatusColor(alert.status)}>
                {alert.status}
              </Badge>
              <span className="text-xs text-muted-foreground">
                <Clock className="h-3 w-3 inline mr-1" />
                {format(new Date(alert.startTime), 'MMM d, HH:mm:ss')}
              </span>
              <span className="text-xs">{alert.resource}</span>
            </div>
            {alert.status === 'firing' && onAcknowledge && (
              <Button 
                size="sm" 
                variant="outline"
                onClick={() => onAcknowledge(alert.id)}
              >
                Acknowledge
              </Button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

const VMMetricsTable: React.FC<{ vms: VMMetrics[] }> = ({ vms }) => {
  return (
    <Table>
      <TableCaption>List of monitored virtual machines</TableCaption>
      <TableHeader>
        <TableRow>
          <TableHead>Name</TableHead>
          <TableHead>Status</TableHead>
          <TableHead>CPU</TableHead>
          <TableHead>Memory</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {vms.map((vm) => (
          <TableRow key={vm.vmId}>
            <TableCell className="font-medium">{vm.name}</TableCell>
            <TableCell>
              <Badge variant="outline" className={getVmStatusColor(vm.status)}>
                {vm.status}
              </Badge>
            </TableCell>
            {[vm.cpuUsage, vm.memoryUsage].map((usage, column) => (
              <TableCell key={column}>
                <div className="flex flex-col">
                  <span className="text-sm">{formatPercentage(usage)}</span>
                  {usage !== undefined && <Progress value={usage} className="h-1 w-24" />}
                </div>
              </TableCell>
            ))}
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
};

// Main Dashboard Component
const MonitoringDashboard: React.FC = () => {
  const { toast } = useToast();
  // Acknowledging needs the operator role; the button is hidden for others.
  const canAcknowledge = useRole(isOperatorRole) === true;
  const [timeRange, setTimeRange] = useState<string>(TIME_RANGES[1].value);
  const [activeTab, setActiveTab] = useState<string>('overview');
  const rangeSeconds = TIME_RANGES.find((r) => r.value === timeRange)?.seconds ?? 3600;
  const timeFormat = rangeSeconds > 24 * 60 * 60 ? 'MMM d HH:mm' : 'HH:mm';
  
  // API Queries
  const { 
    data: systemMetrics,
    refetch: refetchMetrics,
  } = useQuery({
    queryKey: ['systemMetrics'],
    queryFn: async () => {
      const response = await fetch(buildApiV1Url('/monitoring/metrics'), { headers: authHeaders() });
      if (!response.ok) {
        throw new Error('Failed to fetch system metrics');
      }
      return response.json();
    },
    refetchInterval: 30000, // Refetch every 30 seconds
  });

  // The history is read apart from the current sample: it changes once per
  // collector interval (30 s), not with every live metrics message.
  const {
    data: history,
    isPending: isLoadingHistory,
    isError: historyFailed,
    refetch: refetchHistory,
  } = useQuery({
    queryKey: ['metricsHistory', rangeSeconds],
    queryFn: async (): Promise<MetricPoint[]> => {
      const response = await fetch(buildApiV1Url(`/monitoring/metrics?timeRange=${rangeSeconds}`), {
        headers: authHeaders(),
      });
      if (!response.ok) {
        throw new Error('Failed to fetch metric history');
      }
      const body = (await response.json()) as { history?: { points?: MetricPoint[] } };
      return body.history?.points ?? [];
    },
    refetchInterval: 30000,
  });

  const { 
    data: alerts,
    isPending: isLoadingAlerts,
    refetch: refetchAlerts,
  } = useQuery({
    queryKey: ['alerts'],
    queryFn: async (): Promise<Alert[]> => {
      const response = await fetch(buildApiV1Url('/monitoring/alerts'), { headers: authHeaders() });
      if (!response.ok) {
        throw new Error('Failed to fetch alerts');
      }
      const stored = (await response.json()) as StoredAlert[] | null;
      return (stored ?? []).map(toDashboardAlert);
    },
    refetchInterval: 15000, // Refetch every 15 seconds
  });

  const { 
    data: vms,
    isPending: isLoadingVMs,
    refetch: refetchVMs,
  } = useQuery({
    queryKey: ['vms'],
    queryFn: fetchMonitoringVMs,
    refetchInterval: 30000, // Refetch every 30 seconds
  });

  // WebSocket for real-time updates. Token travels via the
  // Sec-WebSocket-Protocol handshake (browsers can't set an Authorization
  // header on a WS upgrade).
  const wsAuthToken = typeof window !== 'undefined' ? localStorage.getItem('novacron_token') : null;
  const wsProtocolsOpt = wsAuthToken ? { protocols: ['bearer', wsAuthToken] } : {};

  const { lastMessage } = useWebSocket(buildWebSocketUrls('/api/ws/metrics')[0], {
    ...wsProtocolsOpt,
    onOpen: () => {
      console.log('WebSocket connected');
    },
    onError: (event) => {
      console.error('WebSocket error:', event);
      toast({
        title: 'WebSocket Error',
        description: 'Failed to connect to real-time updates',
        variant: 'destructive',
      });
    },
    shouldReconnect: () => true,
  });

  // Alerts arrive on a separate channel ({type, data, timestamp} shape) —
  // they never arrive on /api/ws/metrics.
  const { lastMessage: lastAlertMessage } = useWebSocket(buildWebSocketUrls('/api/ws/alerts')[0], {
    ...wsProtocolsOpt,
    shouldReconnect: () => true,
  });

  // Process metrics WebSocket messages
  useEffect(() => {
    if (lastMessage !== null) {
      const data = JSON.parse(lastMessage.data);
      if (data.type === 'metric') {
        refetchMetrics();
      }
    }
  }, [lastMessage, refetchMetrics]);

  // Process alerts WebSocket messages
  useEffect(() => {
    if (lastAlertMessage !== null) {
      const msg = JSON.parse(lastAlertMessage.data);
      if (msg.type === 'security_alert') {
        if (msg.data?.status === 'firing') {
          toast({
            title: `${String(msg.data.severity ?? '').toUpperCase()}: ${msg.data.title ?? ''}`,
            description: msg.data.description,
            variant: 'destructive',
          });
        }
        refetchAlerts();
      } else if (msg.type === 'vm_status') {
        refetchVMs();
      }
    }
  }, [lastAlertMessage, refetchAlerts, refetchVMs, toast]);

  // Handle alert acknowledgment
  const handleAcknowledgeAlert = async (alertId: string) => {
    try {
      const response = await fetch(
        buildApiV1Url(`/monitoring/alerts/${encodeURIComponent(alertId)}/acknowledge`),
        { method: 'POST', headers: authHeaders() },
      );
      if (!response.ok) {
        throw new Error(await failureMessage(response));
      }
      await refetchAlerts();
      toast({
        title: 'Alert Acknowledged',
        description: 'The alert has been marked as acknowledged.',
      });
    } catch (error) {
      toast({
        title: 'Acknowledge Failed',
        description: error instanceof Error ? error.message : String(error),
        variant: 'destructive',
      });
    }
  };

  // Prepare chart data
  const points = history ?? [];
  const series = (key: MetricKey) => points.map((point) => point[key]);
  const sparkline = (key: MetricKey) => series(key).filter((v): v is number => v !== null).slice(-10);
  const hasHistory = (['cpuUsage', 'memoryUsage', 'diskUsage', 'networkUsage'] as const).some(
    (key) => sparkline(key).length > 0,
  );

  const chartData = {
    labels: points.map((point) => format(new Date(point.timestamp), timeFormat)),
    datasets: [
      {
        label: 'CPU Usage (%)',
        data: series('cpuUsage'),
        borderColor: 'rgba(75, 192, 192, 1)',
        backgroundColor: 'rgba(75, 192, 192, 0.2)',
        tension: 0.4,
      },
      {
        label: 'Memory Usage (%)',
        data: series('memoryUsage'),
        borderColor: 'rgba(153, 102, 255, 1)',
        backgroundColor: 'rgba(153, 102, 255, 0.2)',
        tension: 0.4,
      },
      {
        label: 'Disk Usage (%)',
        data: series('diskUsage'),
        borderColor: 'rgba(255, 159, 64, 1)',
        backgroundColor: 'rgba(255, 159, 64, 0.2)',
        tension: 0.4,
      },
      {
        label: 'Network (MiB/s)',
        data: series('networkUsage'),
        borderColor: 'rgba(54, 162, 235, 1)',
        backgroundColor: 'rgba(54, 162, 235, 0.2)',
        tension: 0.4,
        yAxisID: 'network',
      },
    ],
  };

  const chartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        position: 'top' as const,
      },
      tooltip: {
        mode: 'index' as const,
        intersect: false,
      },
    },
    scales: {
      y: {
        beginAtZero: true,
        max: 100,
      },
      network: {
        beginAtZero: true,
        position: 'right' as const,
        grid: {
          drawOnChartArea: false,
        },
      },
    },
  };

  // Alert statistics
  const alertStats = React.useMemo(() => {
    if (!alerts) return { critical: 0, error: 0, warning: 0, info: 0 };
    
    return {
      critical: alerts.filter((a: Alert) => a.severity === 'critical' && a.status === 'firing').length,
      error: alerts.filter((a: Alert) => a.severity === 'error' && a.status === 'firing').length,
      warning: alerts.filter((a: Alert) => a.severity === 'warning' && a.status === 'firing').length,
      info: alerts.filter((a: Alert) => a.severity === 'info' && a.status === 'firing').length,
    };
  }, [alerts]);

  // VM statistics
  const vmStats = React.useMemo(() => {
    const list = vms ?? [];
    // A dash until the list has loaded: 0 would claim there are no VMs.
    const count = (status?: string) => (vms ? list.filter((vm) => !status || vm.status === status).length : '—');
    
    return {
      running: count('running'),
      stopped: count('stopped'),
      error: count('error'),
      total: count(),
      avgCpu: average(list.map((vm) => vm.cpuUsage)),
      avgMemory: average(list.map((vm) => vm.memoryUsage)),
    };
  }, [vms]);

  const timeline = alertTimeline(alerts ?? [], rangeSeconds, Date.now(), timeFormat);

  // Handling refresh
  const handleRefresh = () => {
    refetchMetrics();
    refetchHistory();
    refetchAlerts();
    refetchVMs();
    toast({
      title: 'Dashboard Refreshed',
      description: 'The monitoring data has been refreshed',
    });
  };

  return (
    <div className="container mx-auto py-8 space-y-8">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <h1 className="text-3xl font-bold tracking-tight">Monitoring Dashboard</h1>
        <div className="flex flex-wrap items-center gap-4">
          <Select value={timeRange} onValueChange={setTimeRange}>
            <SelectTrigger className="w-[180px]">
              <SelectValue placeholder="Select time range" />
            </SelectTrigger>
            <SelectContent>
              {TIME_RANGES.map((range) => (
                <SelectItem key={range.value} value={range.value}>
                  {range.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Button variant="outline" size="sm" onClick={handleRefresh}>
            <RefreshCw className="h-4 w-4 mr-2" />
            Refresh
          </Button>
        </div>
      </div>

      <Tabs value={activeTab} onValueChange={setActiveTab}>
        <TabsList className="grid w-full grid-cols-3">
          <TabsTrigger value="overview">Overview</TabsTrigger>
          <TabsTrigger value="vms">Virtual Machines</TabsTrigger>
          <TabsTrigger value="alerts">Alerts</TabsTrigger>
        </TabsList>
        
        {/* Overview Tab */}
        <TabsContent value="overview" className="space-y-6">
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            <MetricCard
              title="System CPU Usage"
              value={formatPercentage(systemMetrics?.currentCpuUsage)}
              icon={<Cpu />}
              sparklineData={sparkline('cpuUsage')}
            />
            <MetricCard
              title="Memory Usage"
              value={formatPercentage(systemMetrics?.currentMemoryUsage)}
              icon={<MemoryStick />}
              sparklineData={sparkline('memoryUsage')}
            />
            <MetricCard
              title="Disk Usage"
              value={formatPercentage(systemMetrics?.currentDiskUsage)}
              icon={<HardDrive />}
              sparklineData={sparkline('diskUsage')}
            />
            <MetricCard
              title="Network Usage"
              value={typeof systemMetrics?.currentNetworkUsage === 'number' ? `${systemMetrics.currentNetworkUsage.toFixed(2)} MiB/s` : 'N/A'}
              icon={<Network />}
              sparklineData={sparkline('networkUsage')}
            />
          </div>

          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            <Card className="col-span-2 row-span-2">
              <CardHeader>
                <CardTitle>System Metrics Over Time</CardTitle>
                <CardDescription>
                  This node&apos;s resource usage over the selected time range
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="h-80">
                  {hasHistory ? (
                    <Line data={chartData} options={chartOptions} />
                  ) : (
                    <div className="flex h-full items-center justify-center text-sm text-muted-foreground">
                      {historyFailed
                        ? 'Failed to load the metric history.'
                        : isLoadingHistory
                          ? 'Loading metric history...'
                          : 'No samples recorded in this time range.'}
                    </div>
                  )}
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Virtual Machines</CardTitle>
                <CardDescription>Status of managed VMs</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="text-center pb-4">
                  <div className="text-3xl font-bold">{vmStats.total}</div>
                  <p className="text-xs text-muted-foreground">Total VMs</p>
                </div>
                <div className="grid grid-cols-3 gap-2 text-center">
                  <div className="bg-green-100 p-2 rounded-md dark:bg-green-900/20">
                    <div className="text-xl font-bold text-green-600 dark:text-green-400">{vmStats.running}</div>
                    <p className="text-xs text-green-600 dark:text-green-400">Running</p>
                  </div>
                  <div className="bg-amber-100 p-2 rounded-md dark:bg-amber-900/20">
                    <div className="text-xl font-bold text-amber-600 dark:text-amber-400">{vmStats.stopped}</div>
                    <p className="text-xs text-amber-600 dark:text-amber-400">Stopped</p>
                  </div>
                  <div className="bg-red-100 p-2 rounded-md dark:bg-red-900/20">
                    <div className="text-xl font-bold text-red-600 dark:text-red-400">{vmStats.error}</div>
                    <p className="text-xs text-red-600 dark:text-red-400">Error</p>
                  </div>
                </div>
              </CardContent>
              <CardFooter>
                <Button variant="outline" size="sm" className="w-full" onClick={() => setActiveTab('vms')}>
                  View Details
                </Button>
              </CardFooter>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Active Alerts</CardTitle>
                <CardDescription>Current system alerts</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="text-center pb-4">
                  <div className="text-3xl font-bold">
                    {alertStats.critical + alertStats.error + alertStats.warning + alertStats.info}
                  </div>
                  <p className="text-xs text-muted-foreground">Total Alerts</p>
                </div>
                <div className="grid grid-cols-2 gap-2 text-center">
                  <div className="bg-red-100 p-2 rounded-md dark:bg-red-900/20">
                    <div className="text-xl font-bold text-red-600 dark:text-red-400">
                      {alertStats.critical}
                    </div>
                    <p className="text-xs text-red-600 dark:text-red-400">Critical</p>
                  </div>
                  <div className="bg-orange-100 p-2 rounded-md dark:bg-orange-900/20">
                    <div className="text-xl font-bold text-orange-600 dark:text-orange-400">
                      {alertStats.error}
                    </div>
                    <p className="text-xs text-orange-600 dark:text-orange-400">Error</p>
                  </div>
                  <div className="bg-amber-100 p-2 rounded-md dark:bg-amber-900/20">
                    <div className="text-xl font-bold text-amber-600 dark:text-amber-400">
                      {alertStats.warning}
                    </div>
                    <p className="text-xs text-amber-600 dark:text-amber-400">Warning</p>
                  </div>
                  <div className="bg-blue-100 p-2 rounded-md dark:bg-blue-900/20">
                    <div className="text-xl font-bold text-blue-600 dark:text-blue-400">
                      {alertStats.info}
                    </div>
                    <p className="text-xs text-blue-600 dark:text-blue-400">Info</p>
                  </div>
                </div>
              </CardContent>
              <CardFooter>
                <Button variant="outline" size="sm" className="w-full" onClick={() => setActiveTab('alerts')}>
                  View Details
                </Button>
              </CardFooter>
            </Card>
          </div>
        </TabsContent>
        
        {/* Virtual Machines Tab */}
        <TabsContent value="vms" className="space-y-6">
          <div className="grid gap-4 grid-cols-3">
            <Card>
              <CardHeader>
                <CardTitle>VM Summary</CardTitle>
                <CardDescription>Overview of managed virtual machines</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="flex justify-between items-center">
                  <div className="text-center">
                    <div className="text-2xl font-bold">{vmStats.total}</div>
                    <p className="text-xs text-muted-foreground">Total VMs</p>
                  </div>
                  <div className="text-center">
                    <div className="text-2xl font-bold text-green-600 dark:text-green-400">{vmStats.running}</div>
                    <p className="text-xs text-green-600 dark:text-green-400">Running</p>
                  </div>
                  <div className="text-center">
                    <div className="text-2xl font-bold text-amber-600 dark:text-amber-400">{vmStats.stopped}</div>
                    <p className="text-xs text-amber-600 dark:text-amber-400">Stopped</p>
                  </div>
                </div>
              </CardContent>
            </Card>
            <Card>
              <CardHeader>
                <CardTitle>Average Resource Usage</CardTitle>
                <CardDescription>Across all running VMs</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="space-y-2">
                  <div>
                    <div className="flex justify-between mb-1">
                      <span className="text-sm">CPU</span>
                      <span className="text-sm">{formatPercentage(vmStats.avgCpu)}</span>
                    </div>
                    {vmStats.avgCpu !== null && <Progress value={vmStats.avgCpu} className="h-2" />}
                  </div>
                  <div>
                    <div className="flex justify-between mb-1">
                      <span className="text-sm">Memory</span>
                      <span className="text-sm">{formatPercentage(vmStats.avgMemory)}</span>
                    </div>
                    {vmStats.avgMemory !== null && <Progress value={vmStats.avgMemory} className="h-2" />}
                  </div>
                </div>
              </CardContent>
            </Card>
            <Card>
              <CardHeader>
                <CardTitle>Actions</CardTitle>
                <CardDescription>VM management operations</CardDescription>
              </CardHeader>
              <CardContent className="space-y-2">
                <Button asChild variant="outline" size="sm" className="w-full justify-start">
                  <Link href="/vms">
                    <Server className="mr-2 h-4 w-4" />
                    Provision New VM
                  </Link>
                </Button>
                <Button asChild variant="outline" size="sm" className="w-full justify-start">
                  <Link href="/storage">
                    <Database className="mr-2 h-4 w-4" />
                    Storage Management
                  </Link>
                </Button>
              </CardContent>
            </Card>
          </div>
          
          <Card>
            <CardHeader>
              <CardTitle>Virtual Machines</CardTitle>
              <CardDescription>All monitored virtual machines in the system</CardDescription>
            </CardHeader>
            <CardContent>
              {isLoadingVMs ? (
                <div className="text-center py-8">
                  <p className="text-muted-foreground">Loading VM metrics...</p>
                </div>
              ) : vms && vms.length > 0 ? (
                <VMMetricsTable vms={vms} />
              ) : (
                <div className="text-center py-8">
                  <p className="text-muted-foreground">
                    {vms ? 'No virtual machines found.' : 'Failed to load virtual machines.'}
                  </p>
                </div>
              )}
            </CardContent>
          </Card>
        </TabsContent>

        {/* Alerts Tab */}
        <TabsContent value="alerts" className="space-y-6">
          <div className="grid gap-4 grid-cols-4">
            <Card className="col-span-1">
              <CardHeader>
                <CardTitle>Alert Status</CardTitle>
                <CardDescription>Active alerts by severity</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="space-y-2">
                  <div className="flex justify-between items-center">
                    <span className="text-sm flex items-center">
                      <span className="h-3 w-3 rounded-full bg-red-500 inline-block mr-2" />
                      Critical
                    </span>
                    <Badge variant="outline" className="bg-red-100 text-red-600 dark:bg-red-900/20 dark:text-red-400">
                      {alertStats.critical}
                    </Badge>
                  </div>
                  <div className="flex justify-between items-center">
                    <span className="text-sm flex items-center">
                      <span className="h-3 w-3 rounded-full bg-orange-500 inline-block mr-2" />
                      Error
                    </span>
                    <Badge variant="outline" className="bg-orange-100 text-orange-600 dark:bg-orange-900/20 dark:text-orange-400">
                      {alertStats.error}
                    </Badge>
                  </div>
                  <div className="flex justify-between items-center">
                    <span className="text-sm flex items-center">
                      <span className="h-3 w-3 rounded-full bg-amber-500 inline-block mr-2" />
                      Warning
                    </span>
                    <Badge variant="outline" className="bg-amber-100 text-amber-600 dark:bg-amber-900/20 dark:text-amber-400">
                      {alertStats.warning}
                    </Badge>
                  </div>
                  <div className="flex justify-between items-center">
                    <span className="text-sm flex items-center">
                      <span className="h-3 w-3 rounded-full bg-blue-500 inline-block mr-2" />
                      Info
                    </span>
                    <Badge variant="outline" className="bg-blue-100 text-blue-600 dark:bg-blue-900/20 dark:text-blue-400">
                      {alertStats.info}
                    </Badge>
                  </div>
                </div>
              </CardContent>
            </Card>
            <Card className="col-span-3">
              <CardHeader>
                <CardTitle>Alert Timeline</CardTitle>
                <CardDescription>
                  Alerts raised in the selected time range, among those the server still holds
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="h-56">
                  <Bar 
                    data={timeline}
                    options={{
                      responsive: true,
                      maintainAspectRatio: false,
                      scales: {
                        x: {
                          stacked: true,
                        },
                        y: {
                          stacked: true,
                          beginAtZero: true,
                        },
                      },
                    }}
                  />
                </div>
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <CardTitle>Current Alerts</CardTitle>
              <CardDescription>Active and recent alerts</CardDescription>
            </CardHeader>
            <CardContent>
              {isLoadingAlerts ? (
                <div className="text-center py-8">
                  <p className="text-muted-foreground">Loading alerts...</p>
                </div>
              ) : alerts && alerts.length > 0 ? (
                <div className="space-y-2">
                  {alerts.map((alert: Alert) => (
                    <AlertItem 
                      key={alert.id} 
                      alert={alert} 
                      onAcknowledge={canAcknowledge ? (id) => { void handleAcknowledgeAlert(id); } : undefined}
                    />
                  ))}
                </div>
              ) : (
                <div className="text-center py-8">
                  <p className="text-muted-foreground">No alerts found.</p>
                </div>
              )}
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>
    </div>
  );
};

export default MonitoringDashboard;
