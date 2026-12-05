'use client';

import React, { useState, useEffect } from 'react';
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
  ArcElement,
} from 'chart.js';
import { Line, Bar, Doughnut } from 'react-chartjs-2';
import { format, addHours, subHours } from 'date-fns';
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
  Layers,
  RefreshCw,
  Server,
  Cpu,
  MemoryStick,
  Network,
  Database,
  Activity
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

// Import new visualization components
import {
  HeatmapChart,
  NetworkTopology,
  PredictiveChart,
  ResourceTreemap,
  AlertCorrelation
} from '@/components/visualizations';
import { buildApiV1Url, buildWebSocketUrls } from '@/lib/api/origin';
import { authService } from '@/lib/auth';

// Register Chart.js components
ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  Title,
  Tooltip,
  Legend,
  ArcElement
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

export interface VMMetrics {
  vmId: string;
  name: string;
  cpuUsage: number;
  memoryUsage: number;
  diskUsage: number;
  networkRx: number;
  networkTx: number;
  iops: number;
  status: 'running' | 'stopped' | 'error' | 'unknown';
}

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

// Helper functions
const formatBytes = (bytes: number, decimals = 2): string => {
  if (bytes === 0) return '0 Bytes';
  
  const k = 1024;
  const dm = decimals < 0 ? 0 : decimals;
  const sizes = ['Bytes', 'KB', 'MB', 'GB', 'TB', 'PB', 'EB', 'ZB', 'YB'];
  
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  
  return `${parseFloat((bytes / Math.pow(k, i)).toFixed(dm))  } ${  sizes[i]}`;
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
  change?: number;
  sparklineData?: number[];
}> = ({ title, value, icon, change, sparklineData }) => {
  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
        <CardTitle className="text-sm font-medium">{title}</CardTitle>
        <div className="h-4 w-4 text-muted-foreground">{icon}</div>
      </CardHeader>
      <CardContent>
        <div className="text-2xl font-bold">{value}</div>
        {change !== undefined && (
          <p className={`text-xs ${change >= 0 ? 'text-green-500' : 'text-red-500'}`}>
            {change > 0 ? '+' : ''}{change}% from last period
          </p>
        )}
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

const AlertItem: React.FC<{ alert: Alert; onAcknowledge: (id: string) => void }> = ({ 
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
            {alert.status === 'firing' && (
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
          <TableHead>Disk</TableHead>
          <TableHead>Network</TableHead>
          <TableHead>IOPS</TableHead>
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
            <TableCell>
              <div className="flex flex-col">
                <span className="text-sm">{formatPercentage(vm.cpuUsage)}</span>
                <Progress value={vm.cpuUsage} className="h-1 w-24" />
              </div>
            </TableCell>
            <TableCell>
              <div className="flex flex-col">
                <span className="text-sm">{formatPercentage(vm.memoryUsage)}</span>
                <Progress value={vm.memoryUsage} className="h-1 w-24" />
              </div>
            </TableCell>
            <TableCell>
              <div className="flex flex-col">
                <span className="text-sm">{formatPercentage(vm.diskUsage)}</span>
                <Progress value={vm.diskUsage} className="h-1 w-24" />
              </div>
            </TableCell>
            <TableCell>
              <div className="text-sm">
                <span className="block">↑ {formatBytes(vm.networkTx)}/s</span>
                <span className="block">↓ {formatBytes(vm.networkRx)}/s</span>
              </div>
            </TableCell>
            <TableCell>{vm.iops} IOPS</TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
};

// Main Dashboard Component
const MonitoringDashboard: React.FC = () => {
  const { toast } = useToast();
  const [timeRange, setTimeRange] = useState<string>(TIME_RANGES[1].value);
  const [activeTab, setActiveTab] = useState<string>('overview');
  
  // API Queries
  const { 
    data: systemMetrics,
    isLoading: _isLoadingMetrics,
    refetch: refetchMetrics,
  } = useQuery({
    queryKey: ['systemMetrics', timeRange],
    queryFn: async () => {
      const rangeSeconds = TIME_RANGES.find(r => r.value === timeRange)?.seconds || 3600;
      const response = await fetch(buildApiV1Url(`/monitoring/metrics?timeRange=${rangeSeconds}`));
      if (!response.ok) {
        throw new Error('Failed to fetch system metrics');
      }
      return response.json();
    },
    refetchInterval: 30000, // Refetch every 30 seconds
  });

  const { 
    data: alerts,
    isLoading: isLoadingAlerts,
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
    isLoading: isLoadingVMs,
    refetch: refetchVMs,
  } = useQuery({
    queryKey: ['vms'],
    queryFn: async () => {
      const response = await fetch(buildApiV1Url('/monitoring/vms'));
      if (!response.ok) {
        throw new Error('Failed to fetch VM metrics');
      }
      return response.json();
    },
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
  const cpuData = systemMetrics?.cpuTimeseriesData || [];
  const memoryData = systemMetrics?.memoryTimeseriesData || [];
  const diskData = systemMetrics?.diskTimeseriesData || [];
  const networkData = systemMetrics?.networkTimeseriesData || [];
  
  const timeLabels = systemMetrics?.timeLabels || 
    Array(24).fill(0).map((_, i) => format(new Date(Date.now() - (23 - i) * 3600 * 1000), 'HH:mm'));

  const chartData = {
    labels: timeLabels,
    datasets: [
      {
        label: 'CPU Usage (%)',
        data: cpuData,
        borderColor: 'rgba(75, 192, 192, 1)',
        backgroundColor: 'rgba(75, 192, 192, 0.2)',
        tension: 0.4,
      },
      {
        label: 'Memory Usage (%)',
        data: memoryData,
        borderColor: 'rgba(153, 102, 255, 1)',
        backgroundColor: 'rgba(153, 102, 255, 0.2)',
        tension: 0.4,
      },
      {
        label: 'Disk Usage (%)',
        data: diskData,
        borderColor: 'rgba(255, 159, 64, 1)',
        backgroundColor: 'rgba(255, 159, 64, 0.2)',
        tension: 0.4,
      },
      {
        label: 'Network (Mbps)',
        data: networkData,
        borderColor: 'rgba(54, 162, 235, 1)',
        backgroundColor: 'rgba(54, 162, 235, 0.2)',
        tension: 0.4,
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
    if (!vms) return { running: 0, stopped: 0, error: 0, total: 0, avgCpu: 0, avgMemory: 0, avgDisk: 0 };
    
    const running = vms.filter((vm: VMMetrics) => vm.status === 'running').length;
    const stopped = vms.filter((vm: VMMetrics) => vm.status === 'stopped').length;
    const error = vms.filter((vm: VMMetrics) => vm.status === 'error').length;
    const total = vms.length;
    
    const avgCpu = vms.reduce((acc: number, vm: VMMetrics) => acc + vm.cpuUsage, 0) / (total || 1);
    const avgMemory = vms.reduce((acc: number, vm: VMMetrics) => acc + vm.memoryUsage, 0) / (total || 1);
    const avgDisk = vms.reduce((acc: number, vm: VMMetrics) => acc + vm.diskUsage, 0) / (total || 1);
    
    return { running, stopped, error, total, avgCpu, avgMemory, avgDisk };
  }, [vms]);

  // Handling refresh
  const handleRefresh = () => {
    refetchMetrics();
    refetchAlerts();
    refetchVMs();
    toast({
      title: 'Dashboard Refreshed',
      description: 'The monitoring data has been refreshed',
    });
  };

  return (
    <div className="container mx-auto py-8 space-y-8">
      <div className="flex justify-between items-center">
        <h1 className="text-3xl font-bold tracking-tight">Monitoring Dashboard</h1>
        <div className="flex items-center space-x-4">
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

      <Tabs defaultValue={activeTab} onValueChange={setActiveTab}>
        <TabsList className="grid w-full grid-cols-5">
          <TabsTrigger value="overview">Overview</TabsTrigger>
          <TabsTrigger value="vms">Virtual Machines</TabsTrigger>
          <TabsTrigger value="alerts">Alerts</TabsTrigger>
          <TabsTrigger value="analytics">Analytics</TabsTrigger>
          <TabsTrigger value="advanced">Advanced Analytics</TabsTrigger>
        </TabsList>
        
        {/* Overview Tab */}
        <TabsContent value="overview" className="space-y-6">
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            <MetricCard
              title="System CPU Usage"
              value={formatPercentage(systemMetrics?.currentCpuUsage)}
              icon={<Cpu />}
              change={systemMetrics?.cpuChangePercentage}
              sparklineData={cpuData.slice(-10)}
            />
            <MetricCard
              title="Memory Usage"
              value={formatPercentage(systemMetrics?.currentMemoryUsage)}
              icon={<MemoryStick />}
              change={systemMetrics?.memoryChangePercentage}
              sparklineData={memoryData.slice(-10)}
            />
            <MetricCard
              title="Disk Usage"
              value={formatPercentage(systemMetrics?.currentDiskUsage)}
              icon={<HardDrive />}
              change={systemMetrics?.diskChangePercentage}
              sparklineData={diskData.slice(-10)}
            />
            <MetricCard
              title="Network Usage"
              value={typeof systemMetrics?.currentNetworkUsage === 'number' ? `${Math.round(systemMetrics.currentNetworkUsage)} Mbps` : 'N/A'}
              icon={<Network />}
              change={systemMetrics?.networkChangePercentage}
              sparklineData={networkData.slice(-10)}
            />
          </div>

          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            <Card className="col-span-2 row-span-2">
              <CardHeader>
                <CardTitle>System Metrics Over Time</CardTitle>
                <CardDescription>
                  Resource usage trends for the selected time period
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="h-80">
                  <Line data={chartData} options={chartOptions} />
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
                    <Progress value={vmStats.avgCpu} className="h-2" />
                  </div>
                  <div>
                    <div className="flex justify-between mb-1">
                      <span className="text-sm">Memory</span>
                      <span className="text-sm">{formatPercentage(vmStats.avgMemory)}</span>
                    </div>
                    <Progress value={vmStats.avgMemory} className="h-2" />
                  </div>
                  <div>
                    <div className="flex justify-between mb-1">
                      <span className="text-sm">Disk</span>
                      <span className="text-sm">{formatPercentage(vmStats.avgDisk)}</span>
                    </div>
                    <Progress value={vmStats.avgDisk} className="h-2" />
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
                <Button variant="outline" size="sm" className="w-full justify-start">
                  <Server className="mr-2 h-4 w-4" />
                  Provision New VM
                </Button>
                <Button variant="outline" size="sm" className="w-full justify-start">
                  <Activity className="mr-2 h-4 w-4" />
                  System Diagnostics
                </Button>
                <Button variant="outline" size="sm" className="w-full justify-start">
                  <Database className="mr-2 h-4 w-4" />
                  Storage Management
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
                  <p className="text-muted-foreground">No virtual machines found.</p>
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
                <CardDescription>Alert activity over time</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="h-56">
                  <Bar 
                    data={{
                      labels: ['6h ago', '5h ago', '4h ago', '3h ago', '2h ago', '1h ago', 'Now'],
                      datasets: [
                        {
                          label: 'Critical',
                          data: [2, 1, 3, 0, 2, 1, alertStats.critical],
                          backgroundColor: 'rgba(220, 38, 38, 0.8)',
                        },
                        {
                          label: 'Error',
                          data: [3, 2, 4, 1, 3, 2, alertStats.error],
                          backgroundColor: 'rgba(234, 88, 12, 0.8)',
                        },
                        {
                          label: 'Warning',
                          data: [5, 4, 6, 3, 5, 4, alertStats.warning],
                          backgroundColor: 'rgba(245, 158, 11, 0.8)',
                        },
                        {
                          label: 'Info',
                          data: [7, 6, 8, 5, 7, 6, alertStats.info],
                          backgroundColor: 'rgba(59, 130, 246, 0.8)',
                        },
                      ],
                    }}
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
                      onAcknowledge={(id) => { void handleAcknowledgeAlert(id); }}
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

        {/* Analytics Tab */}
        <TabsContent value="analytics" className="space-y-6">
          <div className="grid gap-4 grid-cols-1">
            <Card>
              <CardHeader>
                <CardTitle>Resource Usage Analysis</CardTitle>
                <CardDescription>Pattern analysis and trend detection</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="grid grid-cols-2 gap-8">
                  <div>
                    <h4 className="font-medium mb-2">CPU Trend Analysis</h4>
                    <div className="h-60">
                      <Line
                        data={{
                          labels: timeLabels,
                          datasets: [
                            {
                              label: 'CPU Usage (%)',
                              data: cpuData,
                              borderColor: 'rgba(75, 192, 192, 1)',
                              backgroundColor: 'rgba(75, 192, 192, 0.2)',
                              tension: 0.4,
                              fill: true,
                            },
                          ],
                        }}
                        options={{
                          responsive: true,
                          maintainAspectRatio: false,
                          scales: {
                            y: {
                              beginAtZero: true,
                              max: 100,
                            },
                          },
                        }}
                      />
                    </div>
                    <div className="mt-2">
                      <p className="text-sm text-muted-foreground">
                        {systemMetrics?.cpuAnalysis || 'No analysis data available.'}
                      </p>
                    </div>
                  </div>
                  <div>
                    <h4 className="font-medium mb-2">Memory Allocation</h4>
                    <div className="h-60">
                      {typeof systemMetrics?.memoryInUse === 'number' ||
                      typeof systemMetrics?.memoryAvailable === 'number' ||
                      typeof systemMetrics?.memoryReserved === 'number' ||
                      typeof systemMetrics?.memoryCached === 'number' ? (
                        <Doughnut
                          data={{
                            labels: ['In Use', 'Available', 'Reserved', 'Cached'],
                            datasets: [
                              {
                                data: [
                                  systemMetrics?.memoryInUse ?? 0,
                                  systemMetrics?.memoryAvailable ?? 0,
                                  systemMetrics?.memoryReserved ?? 0,
                                  systemMetrics?.memoryCached ?? 0,
                                ],
                                backgroundColor: [
                                  'rgba(153, 102, 255, 0.8)',
                                  'rgba(75, 192, 192, 0.8)',
                                  'rgba(255, 159, 64, 0.8)',
                                  'rgba(54, 162, 235, 0.8)',
                                ],
                                borderWidth: 1,
                              },
                            ],
                          }}
                          options={{
                            responsive: true,
                            maintainAspectRatio: false,
                          }}
                        />
                      ) : (
                        <div className="flex h-full items-center justify-center text-sm text-muted-foreground">
                          No memory breakdown data available.
                        </div>
                      )}
                    </div>
                    <div className="mt-2">
                      <p className="text-sm text-muted-foreground">
                        {systemMetrics?.memoryAnalysis || 'No analysis data available.'}
                      </p>
                    </div>
                  </div>
                </div>
              </CardContent>
            </Card>
            
            <Card>
              <CardHeader>
                <CardTitle>Predictive Insights</CardTitle>
                <CardDescription>AI-powered system predictions</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="grid grid-cols-2 gap-8">
                  <div className="space-y-4">
                    <div className="p-4 border rounded-lg">
                      <h4 className="font-medium mb-1 flex items-center">
                        <Server className="h-4 w-4 mr-2" />
                        Resource Forecasting
                      </h4>
                      <p className="text-sm text-muted-foreground">
                        Based on current trends, system resources will be sufficient for the next 30 days. 
                        Consider adding additional storage capacity within 45 days as growth trends indicate 
                        80% usage by that time.
                      </p>
                    </div>
                    <div className="p-4 border rounded-lg">
                      <h4 className="font-medium mb-1 flex items-center">
                        <AlertTriangle className="h-4 w-4 mr-2" />
                        Anomaly Detection
                      </h4>
                      <p className="text-sm text-muted-foreground">
                        Hypervisor node 2 is showing slight performance degradation patterns compared to 
                        historical baseline. This may indicate early hardware issues or resource contention.
                        Scheduled diagnostic recommended.
                      </p>
                    </div>
                  </div>
                  <div className="space-y-4">
                    <div className="p-4 border rounded-lg">
                      <h4 className="font-medium mb-1 flex items-center">
                        <Activity className="h-4 w-4 mr-2" />
                        Performance Optimization
                      </h4>
                      <p className="text-sm text-muted-foreground">
                        VM resource rebalancing across nodes could improve overall system performance by 
                        an estimated 12-15%. Database-heavy VMs on node 3 would benefit from memory 
                        reallocation from underutilized compute-optimized VMs.
                      </p>
                    </div>
                    <div className="p-4 border rounded-lg">
                      <h4 className="font-medium mb-1 flex items-center">
                        <Layers className="h-4 w-4 mr-2" />
                        Workload Patterns
                      </h4>
                      <p className="text-sm text-muted-foreground">
                        System has identified recurring peak usage patterns every Tuesday and Thursday 
                        between 2-4 PM UTC. Consider scheduling non-essential maintenance outside these 
                        windows and potentially allocating additional resources during peaks.
                      </p>
                    </div>
                  </div>
                </div>
              </CardContent>
            </Card>
          </div>
        </TabsContent>
        
        {/* Advanced Analytics Tab */}
        <TabsContent value="advanced" className="space-y-6">
          <div className="grid gap-4 grid-cols-2">
            {/* Predictive Analytics */}
            <PredictiveChart
              title="CPU Usage Forecast"
              description="Predicted CPU usage based on historical patterns"
              metricName="CPU Usage"
              metricUnit="%"
              historicalData={[
                { timestamp: subHours(new Date(), 24).toISOString(), value: 45 },
                { timestamp: subHours(new Date(), 23).toISOString(), value: 42 },
                { timestamp: subHours(new Date(), 22).toISOString(), value: 47 },
                { timestamp: subHours(new Date(), 21).toISOString(), value: 52 },
                { timestamp: subHours(new Date(), 20).toISOString(), value: 58 },
                { timestamp: subHours(new Date(), 19).toISOString(), value: 63 },
                { timestamp: subHours(new Date(), 18).toISOString(), value: 68 },
                { timestamp: subHours(new Date(), 17).toISOString(), value: 72 },
                { timestamp: subHours(new Date(), 16).toISOString(), value: 75 },
                { timestamp: subHours(new Date(), 15).toISOString(), value: 78 },
                { timestamp: subHours(new Date(), 14).toISOString(), value: 76 },
                { timestamp: subHours(new Date(), 13).toISOString(), value: 72 },
                { timestamp: subHours(new Date(), 12).toISOString(), value: 68 },
                { timestamp: subHours(new Date(), 11).toISOString(), value: 64 },
                { timestamp: subHours(new Date(), 10).toISOString(), value: 60 },
                { timestamp: subHours(new Date(), 9).toISOString(), value: 58 },
                { timestamp: subHours(new Date(), 8).toISOString(), value: 55 },
                { timestamp: subHours(new Date(), 7).toISOString(), value: 52 },
                { timestamp: subHours(new Date(), 6).toISOString(), value: 48 },
                { timestamp: subHours(new Date(), 5).toISOString(), value: 45 },
                { timestamp: subHours(new Date(), 4).toISOString(), value: 42 },
                { timestamp: subHours(new Date(), 3).toISOString(), value: 40 },
                { timestamp: subHours(new Date(), 2).toISOString(), value: 38 },
                { timestamp: subHours(new Date(), 1).toISOString(), value: 42 },
              ]}
              predictedData={[
                { timestamp: new Date().toISOString(), value: 45, upperBound: 50, lowerBound: 40 },
                { timestamp: addHours(new Date(), 1).toISOString(), value: 48, upperBound: 55, lowerBound: 41 },
                { timestamp: addHours(new Date(), 2).toISOString(), value: 52, upperBound: 60, lowerBound: 44 },
                { timestamp: addHours(new Date(), 3).toISOString(), value: 58, upperBound: 67, lowerBound: 49 },
                { timestamp: addHours(new Date(), 4).toISOString(), value: 65, upperBound: 75, lowerBound: 55 },
                { timestamp: addHours(new Date(), 5).toISOString(), value: 72, upperBound: 82, lowerBound: 62 },
                { timestamp: addHours(new Date(), 6).toISOString(), value: 78, upperBound: 88, lowerBound: 68 },
                { timestamp: addHours(new Date(), 7).toISOString(), value: 82, upperBound: 92, lowerBound: 72 },
                { timestamp: addHours(new Date(), 8).toISOString(), value: 80, upperBound: 90, lowerBound: 70 },
                { timestamp: addHours(new Date(), 9).toISOString(), value: 75, upperBound: 85, lowerBound: 65 },
                { timestamp: addHours(new Date(), 10).toISOString(), value: 68, upperBound: 78, lowerBound: 58 },
                { timestamp: addHours(new Date(), 11).toISOString(), value: 60, upperBound: 70, lowerBound: 50 },
              ]}
              anomalies={[
                { timestamp: addHours(new Date(), 5).toISOString(), severity: 'medium', message: 'Unusual spike in CPU usage' }
              ]}
            />
            
            {/* Resource Utilization Treemap */}
            <ResourceTreemap
              title="Resource Utilization"
              description="Hierarchical view of resource usage across the system"
              data={{
                id: 'root',
                name: 'System',
                value: 100,
                children: [
                  {
                    id: 'compute',
                    name: 'Compute',
                    value: 65,
                    children: [
                      { id: 'vm-1', name: 'VM-1', value: 78 },
                      { id: 'vm-2', name: 'VM-2', value: 45 },
                      { id: 'vm-3', name: 'VM-3', value: 92 },
                      { id: 'vm-4', name: 'VM-4', value: 58 },
                      { id: 'vm-5', name: 'VM-5', value: 62 },
                    ]
                  },
                  {
                    id: 'storage',
                    name: 'Storage',
                    value: 72,
                    children: [
                      { id: 'storage-1', name: 'SSD-1', value: 85 },
                      { id: 'storage-2', name: 'SSD-2', value: 65 },
                      { id: 'storage-3', name: 'HDD-1', value: 45 },
                    ]
                  },
                  {
                    id: 'network',
                    name: 'Network',
                    value: 48,
                    children: [
                      { id: 'network-1', name: 'Switch-1', value: 52 },
                      { id: 'network-2', name: 'Router-1', value: 38 },
                      { id: 'network-3', name: 'Gateway', value: 65 },
                    ]
                  },
                ]
              }}
              height={350}
            />
          </div>
          
          <div className="grid gap-4 grid-cols-2">
            {/* Resource Usage Heatmap */}
            <HeatmapChart
              title="CPU Usage Patterns"
              description="Heatmap showing CPU usage patterns across VMs over time"
              data={[
                { timestamp: '2025-04-11T00:00:00Z', resourceId: 'VM-1', value: 45 },
                { timestamp: '2025-04-11T01:00:00Z', resourceId: 'VM-1', value: 48 },
                { timestamp: '2025-04-11T02:00:00Z', resourceId: 'VM-1', value: 52 },
                { timestamp: '2025-04-11T03:00:00Z', resourceId: 'VM-1', value: 58 },
                { timestamp: '2025-04-11T04:00:00Z', resourceId: 'VM-1', value: 65 },
                { timestamp: '2025-04-11T05:00:00Z', resourceId: 'VM-1', value: 72 },
                { timestamp: '2025-04-11T06:00:00Z', resourceId: 'VM-1', value: 78 },
                
                { timestamp: '2025-04-11T00:00:00Z', resourceId: 'VM-2', value: 35 },
                { timestamp: '2025-04-11T01:00:00Z', resourceId: 'VM-2', value: 38 },
                { timestamp: '2025-04-11T02:00:00Z', resourceId: 'VM-2', value: 42 },
                { timestamp: '2025-04-11T03:00:00Z', resourceId: 'VM-2', value: 48 },
                { timestamp: '2025-04-11T04:00:00Z', resourceId: 'VM-2', value: 55 },
                { timestamp: '2025-04-11T05:00:00Z', resourceId: 'VM-2', value: 62 },
                { timestamp: '2025-04-11T06:00:00Z', resourceId: 'VM-2', value: 68 },
                
                { timestamp: '2025-04-11T00:00:00Z', resourceId: 'VM-3', value: 55 },
                { timestamp: '2025-04-11T01:00:00Z', resourceId: 'VM-3', value: 58 },
                { timestamp: '2025-04-11T02:00:00Z', resourceId: 'VM-3', value: 62 },
                { timestamp: '2025-04-11T03:00:00Z', resourceId: 'VM-3', value: 68 },
                { timestamp: '2025-04-11T04:00:00Z', resourceId: 'VM-3', value: 75 },
                { timestamp: '2025-04-11T05:00:00Z', resourceId: 'VM-3', value: 82 },
                { timestamp: '2025-04-11T06:00:00Z', resourceId: 'VM-3', value: 88 },
                
                { timestamp: '2025-04-11T00:00:00Z', resourceId: 'VM-4', value: 25 },
                { timestamp: '2025-04-11T01:00:00Z', resourceId: 'VM-4', value: 28 },
                { timestamp: '2025-04-11T02:00:00Z', resourceId: 'VM-4', value: 32 },
                { timestamp: '2025-04-11T03:00:00Z', resourceId: 'VM-4', value: 38 },
                { timestamp: '2025-04-11T04:00:00Z', resourceId: 'VM-4', value: 45 },
                { timestamp: '2025-04-11T05:00:00Z', resourceId: 'VM-4', value: 52 },
                { timestamp: '2025-04-11T06:00:00Z', resourceId: 'VM-4', value: 58 },
                
                { timestamp: '2025-04-11T00:00:00Z', resourceId: 'VM-5', value: 65 },
                { timestamp: '2025-04-11T01:00:00Z', resourceId: 'VM-5', value: 68 },
                { timestamp: '2025-04-11T02:00:00Z', resourceId: 'VM-5', value: 72 },
                { timestamp: '2025-04-11T03:00:00Z', resourceId: 'VM-5', value: 78 },
                { timestamp: '2025-04-11T04:00:00Z', resourceId: 'VM-5', value: 85 },
                { timestamp: '2025-04-11T05:00:00Z', resourceId: 'VM-5', value: 92 },
                { timestamp: '2025-04-11T06:00:00Z', resourceId: 'VM-5', value: 95 },
              ]}
            />
            
            {/* Network Topology */}
            <NetworkTopology
              title="System Topology"
              description="Interactive visualization of system components and their relationships"
              data={{
                nodes: [
                  { id: 'host-1', name: 'Host-1', type: 'host', status: 'healthy' },
                  { id: 'vm-1', name: 'VM-1', type: 'vm', status: 'healthy' },
                  { id: 'vm-2', name: 'VM-2', type: 'vm', status: 'warning' },
                  { id: 'vm-3', name: 'VM-3', type: 'vm', status: 'healthy' },
                  { id: 'vm-4', name: 'VM-4', type: 'vm', status: 'error' },
                  { id: 'vm-5', name: 'VM-5', type: 'vm', status: 'healthy' },
                  { id: 'storage-1', name: 'SSD-1', type: 'storage', status: 'healthy' },
                  { id: 'storage-2', name: 'SSD-2', type: 'storage', status: 'healthy' },
                  { id: 'network-1', name: 'Switch', type: 'network', status: 'healthy' },
                ],
                edges: [
                  { source: 'host-1', target: 'vm-1', type: 'dependency' },
                  { source: 'host-1', target: 'vm-2', type: 'dependency' },
                  { source: 'host-1', target: 'vm-3', type: 'dependency' },
                  { source: 'host-1', target: 'vm-4', type: 'dependency' },
                  { source: 'host-1', target: 'vm-5', type: 'dependency' },
                  { source: 'vm-1', target: 'storage-1', type: 'storage', metrics: { latency: 2.5 } },
                  { source: 'vm-2', target: 'storage-1', type: 'storage', metrics: { latency: 3.2 } },
                  { source: 'vm-3', target: 'storage-2', type: 'storage', metrics: { latency: 1.8 } },
                  { source: 'vm-4', target: 'storage-2', type: 'storage', metrics: { latency: 4.5 } },
                  { source: 'vm-5', target: 'storage-1', type: 'storage', metrics: { latency: 2.1 } },
                  { source: 'vm-1', target: 'network-1', type: 'network', metrics: { bandwidth: 100 } },
                  { source: 'vm-2', target: 'network-1', type: 'network', metrics: { bandwidth: 80 } },
                  { source: 'vm-3', target: 'network-1', type: 'network', metrics: { bandwidth: 120 } },
                  { source: 'vm-4', target: 'network-1', type: 'network', metrics: { bandwidth: 60 } },
                  { source: 'vm-5', target: 'network-1', type: 'network', metrics: { bandwidth: 90 } },
                ],
              }}
              height={350}
            />
          </div>
          
          {/* Alert Correlation */}
          <AlertCorrelation
            alerts={[
              {
                id: 'alert-1',
                name: 'High CPU Usage',
                description: 'VM-5 CPU usage exceeds 90%',
                severity: 'warning',
                status: 'firing',
                startTime: new Date().toISOString(),
                labels: { host: 'Host-1', vm: 'VM-5', metric: 'cpu' },
                value: 95,
                resource: 'VM-5',
              },
              {
                id: 'alert-2',
                name: 'Memory Pressure',
                description: 'VM-5 memory usage exceeds 85%',
                severity: 'warning',
                status: 'firing',
                startTime: subHours(new Date(), 1).toISOString(),
                labels: { host: 'Host-1', vm: 'VM-5', metric: 'memory' },
                value: 88,
                resource: 'VM-5',
              },
              {
                id: 'alert-3',
                name: 'Disk I/O Saturation',
                description: 'SSD-1 I/O operations exceeding threshold',
                severity: 'error',
                status: 'firing',
                startTime: subHours(new Date(), 2).toISOString(),
                labels: { storage: 'SSD-1', metric: 'iops' },
                value: 95,
                resource: 'SSD-1',
              },
              {
                id: 'alert-4',
                name: 'Network Latency',
                description: 'Increased network latency detected',
                severity: 'warning',
                status: 'acknowledged',
                startTime: subHours(new Date(), 3).toISOString(),
                labels: { network: 'Switch-1', metric: 'latency' },
                value: 120,
                resource: 'Network',
              },
              {
                id: 'alert-5',
                name: 'VM Unresponsive',
                description: 'VM-4 is not responding to health checks',
                severity: 'critical',
                status: 'firing',
                startTime: subHours(new Date(), 1).toISOString(),
                labels: { host: 'Host-1', vm: 'VM-4', metric: 'health' },
                value: 0,
                resource: 'VM-4',
              },
            ]}
            relations={[
              { source: 'alert-3', target: 'alert-1', type: 'causes', confidence: 0.85 },
              { source: 'alert-3', target: 'alert-2', type: 'causes', confidence: 0.75 },
              { source: 'alert-4', target: 'alert-3', type: 'correlates', confidence: 0.65 },
              { source: 'alert-5', target: 'alert-4', type: 'correlates', confidence: 0.55 },
            ]}
            onAcknowledge={(id) => {
              toast({
                title: 'Alert Acknowledged',
                description: `Alert ${id} has been acknowledged`,
              });
            }}
          />
        </TabsContent>
      </Tabs>
    </div>
  );
};

export default MonitoringDashboard;
