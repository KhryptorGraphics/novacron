'use client';

import React, { useCallback, useEffect, useMemo, useState } from 'react';
import useWebSocket from 'react-use-websocket';
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  Download,
  FileText,
  RefreshCw,
  Shield,
  Zap,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Label } from '@/components/ui/label';
import { Progress } from '@/components/ui/progress';
import { ScrollArea } from '@/components/ui/scroll-area';
import { Switch } from '@/components/ui/switch';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { useToast } from '@/components/ui/use-toast';
import {
  useCompliance,
  useSecurityEvents,
  useSecurityMetrics,
  useVulnerabilityScans,
} from '@/hooks/useSecurity';
import { buildWebSocketUrls } from '@/lib/api/origin';
import {
  SECURITY_ADMIN_ONLY,
  deriveSecurityPosture,
  normalizeStreamEvent,
  securityAPI,
  securityCapabilities,
  type ComplianceRequirement,
  type SecurityEvent,
  type VulnerabilityFinding,
} from '@/lib/api/security';
import { isAdminRole, useRole } from '@/lib/roles';

import AuditLogsPanel from './AuditLogsPanel';
import IncidentsPanel from './IncidentsPanel';
import RoleEditorPanel from './RoleEditorPanel';
import SecurityEventsPanel from './SecurityEventsPanel';
import { formatTimestamp, severityClass } from './securityPresentation';

const SecurityComplianceContent: React.FC = () => {
  const { toast } = useToast();
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [detailRequirement, setDetailRequirement] = useState<ComplianceRequirement | null>(null);
  const refreshInterval = 30;

  const {
    events: securityEvents,
    loading: eventsLoading,
    error: eventsError,
    ingestEvents,
    acknowledgeEvent,
  } = useSecurityEvents(autoRefresh, refreshInterval * 1000);

  const {
    requirements: complianceRequirements,
    categoryBreakdown: complianceByCategory,
    loading: complianceLoading,
    error: complianceError,
    triggerComplianceCheck,
  } = useCompliance();

  const {
    scans: vulnerabilityScans,
    activeScan,
    loading: scansLoading,
    error: scansError,
    startScan,
  } = useVulnerabilityScans();

  const {
    metrics,
    threatTrends,
    loading: metricsLoading,
    error: metricsError,
  } = useSecurityMetrics(autoRefresh, 60000);

  const streamUrl = useMemo(() => buildWebSocketUrls('/api/ws/security/events')[0] ?? null, []);
  const { lastMessage } = useWebSocket(streamUrl, { shouldReconnect: () => true });

  // The server pushes {timestamp, events:[...], threats:[...]} every few
  // seconds on the live channel; merge the events into the same list the REST
  // endpoint feeds. Non-event payloads are ignored.
  useEffect(() => {
    if (!lastMessage || typeof lastMessage.data !== 'string') return;
    try {
      const payload = JSON.parse(lastMessage.data) as { events?: unknown };
      if (!Array.isArray(payload.events)) return;
      const incoming = payload.events
        .map((event) => normalizeStreamEvent(event))
        .filter((event): event is SecurityEvent => event !== null);
      ingestEvents(incoming);
    } catch {
      // A non-JSON frame carries nothing the events feed can render.
    }
  }, [lastMessage, ingestEvents]);

  const chartData = useMemo(() => {
    if (!metrics) {
      return {
        securityScore: 0,
        complianceScore: 0,
        vulnerabilityDistribution: [
          { name: 'Critical', value: 0, color: '#dc2626' },
          { name: 'High', value: 0, color: '#ea580c' },
          { name: 'Medium', value: 0, color: '#ca8a04' },
          { name: 'Low', value: 0, color: '#65a30d' },
          { name: 'Info', value: 0, color: '#0891b2' },
        ],
        threatTrends: [] as Array<{ time: string; threats: number; blocked: number }>,
      };
    }

    return {
      securityScore: metrics.securityScore,
      complianceScore: metrics.complianceScore,
      vulnerabilityDistribution: [
        { name: 'Critical', value: metrics.vulnerabilityCount.critical, color: '#dc2626' },
        { name: 'High', value: metrics.vulnerabilityCount.high, color: '#ea580c' },
        { name: 'Medium', value: metrics.vulnerabilityCount.medium, color: '#ca8a04' },
        { name: 'Low', value: metrics.vulnerabilityCount.low, color: '#65a30d' },
        { name: 'Info', value: metrics.vulnerabilityCount.info, color: '#0891b2' },
      ],
      threatTrends: threatTrends.map((trend) => ({
        time: new Date(trend.timestamp).toLocaleTimeString('en-US', {
          hour: '2-digit',
          minute: '2-digit',
        }),
        threats: trend.threats,
        blocked: trend.blocked,
      })),
    };
  }, [metrics, threatTrends]);

  const securityPosture = useMemo(
    () => deriveSecurityPosture(metrics, securityEvents),
    [metrics, securityEvents],
  );

  const vulnerabilityTotal = chartData.vulnerabilityDistribution.reduce(
    (sum, entry) => sum + entry.value,
    0,
  );

  const handleRunScan = useCallback(
    async (type: string, target = 'production-cluster') => {
      try {
        await startScan(target, type);
      } catch {
        toast({
          title: 'Error',
          description: `Failed to start ${type} vulnerability scan`,
          variant: 'destructive',
        });
      }
    },
    [startScan, toast],
  );

  const handleExportReport = useCallback(
    async (type: string) => {
      try {
        await securityAPI.exportSecurityReport(type === 'audit' ? 'audit' : 'compliance', 'json');
        toast({
          title: 'Export started',
          description: `${type} report download has started.`,
        });
      } catch (error) {
        toast({
          title: 'Export failed',
          description: error instanceof Error ? error.message : `Failed to export ${type} report.`,
          variant: 'destructive',
        });
      }
    },
    [toast],
  );

  const handleRemediateVulnerability = useCallback(
    async (finding: VulnerabilityFinding) => {
      toast({
        title: 'Unavailable',
        description: `Remediation for ${finding.title} is not available on the canonical server yet.`,
      });
    },
    [toast],
  );

  if (eventsLoading || complianceLoading || scansLoading || metricsLoading) {
    return (
      <div className="flex h-96 items-center justify-center">
        <div className="text-center">
          <div className="mx-auto mb-4 h-8 w-8 animate-spin rounded-full border-4 border-blue-500 border-t-transparent" />
          <p>Loading security dashboard...</p>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6 p-6">
      <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
        <div>
          <h1 className="text-3xl font-bold">Security &amp; Compliance</h1>
          <p className="text-muted-foreground">Monitor security posture and compliance status</p>
        </div>
        <div className="flex flex-wrap items-center gap-4">
          <div className="flex items-center gap-2">
            <Switch checked={autoRefresh} onCheckedChange={setAutoRefresh} id="auto-refresh" />
            <Label htmlFor="auto-refresh">Auto-refresh</Label>
          </div>
          <Button
            disabled={!securityCapabilities.exportSecurityReports}
            onClick={() => handleExportReport('security')}
          >
            <Download className="mr-2 h-4 w-4" />
            {securityCapabilities.exportSecurityReports ? 'Export Report' : 'Export Unavailable'}
          </Button>
        </div>
      </div>

      {(eventsError || complianceError || scansError || metricsError) && (
        <Alert>
          <AlertTriangle className="h-4 w-4" />
          <AlertTitle>Partial security data unavailable</AlertTitle>
          <AlertDescription>
            {[eventsError, complianceError, scansError, metricsError].filter(Boolean).join(' ')}
          </AlertDescription>
        </Alert>
      )}

      {(!securityCapabilities.remediateFindings ||
        !securityCapabilities.manageSecurityConfig ||
        !securityCapabilities.performHealthChecks) && (
        <Alert>
          <AlertCircle className="h-4 w-4" />
          <AlertTitle>Some actions are unavailable</AlertTitle>
          <AlertDescription>
            Vulnerability remediation, security configuration, and security health checks remain
            deferred on the canonical server.
          </AlertDescription>
        </Alert>
      )}

      <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
        <Card>
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium">Security Score</CardTitle>
            <Shield className="h-4 w-4 text-muted-foreground" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{chartData.securityScore}%</div>
            <Progress value={chartData.securityScore} className="mt-2" aria-label="Security score" />
            <p className="mt-2 text-xs text-muted-foreground">
              {metrics
                ? `Derived from ${vulnerabilityTotal} vulnerability findings and ${metrics.activeThreats} active threats.`
                : 'The server has not reported security metrics yet.'}
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium">Compliance Score</CardTitle>
            <FileText className="h-4 w-4 text-muted-foreground" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{chartData.complianceScore}%</div>
            <Progress value={chartData.complianceScore} className="mt-2" aria-label="Compliance score" />
            <p className="mt-2 text-xs text-muted-foreground">
              {complianceRequirements.length > 0
                ? `${complianceRequirements.filter((requirement) => requirement.status === 'compliant').length} of ${complianceRequirements.length} requirements met`
                : 'No compliance requirements reported'}
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium">Active Threats</CardTitle>
            <AlertTriangle className="h-4 w-4 text-muted-foreground" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{metrics?.activeThreats ?? 0}</div>
            <div className="mt-2 flex gap-2">
              <Badge
                variant={
                  metrics?.threatLevel === 'critical' || metrics?.threatLevel === 'high'
                    ? 'destructive'
                    : 'secondary'
                }
              >
                {(metrics?.threatLevel || 'low').toUpperCase()}
              </Badge>
              <Badge variant="secondary">{metrics?.blockedThreats ?? 0} Blocked</Badge>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium">Last Scan</CardTitle>
            <Activity className="h-4 w-4 text-muted-foreground" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">
              {vulnerabilityScans[0]?.endTime
                ? formatTimestamp(vulnerabilityScans[0].endTime)
                : 'No scans'}
            </div>
            <p className="mt-2 text-xs text-muted-foreground">
              {vulnerabilityScans.length > 0
                ? `${vulnerabilityScans.length} scan records available`
                : 'No completed scan history reported'}
            </p>
            <Button
              size="sm"
              variant="outline"
              className="mt-2 w-full"
              onClick={() => handleRunScan('full')}
            >
              <RefreshCw className="mr-1 h-3 w-3" />
              Run Now
            </Button>
          </CardContent>
        </Card>
      </div>

      <Tabs defaultValue="overview" className="space-y-4">
        <TabsList className="grid w-full grid-cols-2 sm:grid-cols-4 lg:grid-cols-7">
          <TabsTrigger value="overview">Overview</TabsTrigger>
          <TabsTrigger value="events">Security Events</TabsTrigger>
          <TabsTrigger value="compliance">Compliance</TabsTrigger>
          <TabsTrigger value="vulnerabilities">Vulnerabilities</TabsTrigger>
          <TabsTrigger value="incidents">Incidents</TabsTrigger>
          <TabsTrigger value="access">Access Control</TabsTrigger>
          <TabsTrigger value="audit">Audit Logs</TabsTrigger>
        </TabsList>

        <TabsContent value="overview" className="space-y-4">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle>Security Posture</CardTitle>
                <CardDescription>
                  Axes derived from compliance, vulnerabilities and reported events
                </CardDescription>
              </CardHeader>
              <CardContent>
                {securityPosture.length === 0 ? (
                  <div className="flex h-[300px] items-center justify-center rounded-lg border border-dashed p-6 text-center text-sm text-muted-foreground">
                    The server has not reported enough data to score any posture axis yet.
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height={300}>
                    <RadarChart data={securityPosture}>
                      <PolarGrid />
                      <PolarAngleAxis dataKey="metric" />
                      <PolarRadiusAxis angle={90} domain={[0, 100]} />
                      <Radar
                        name="Score"
                        dataKey="score"
                        stroke="#8b5cf6"
                        fill="#8b5cf6"
                        fillOpacity={0.6}
                      />
                      <Tooltip />
                    </RadarChart>
                  </ResponsiveContainer>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Threat Activity</CardTitle>
                <CardDescription>Detected vs blocked threats over time</CardDescription>
              </CardHeader>
              <CardContent>
                {chartData.threatTrends.length === 0 ? (
                  <div className="flex h-[300px] items-center justify-center rounded-lg border border-dashed p-6 text-center text-sm text-muted-foreground">
                    The server does not report threat trend samples yet.
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height={300}>
                    <AreaChart data={chartData.threatTrends}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="time" />
                      <YAxis />
                      <Tooltip />
                      <Legend />
                      <Area
                        type="monotone"
                        dataKey="threats"
                        stackId="1"
                        stroke="#ef4444"
                        fill="#ef4444"
                        fillOpacity={0.6}
                      />
                      <Area
                        type="monotone"
                        dataKey="blocked"
                        stackId="2"
                        stroke="#22c55e"
                        fill="#22c55e"
                        fillOpacity={0.6}
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Vulnerability Distribution</CardTitle>
                <CardDescription>Current vulnerability findings by severity</CardDescription>
              </CardHeader>
              <CardContent>
                {vulnerabilityTotal === 0 ? (
                  <div className="flex h-[300px] items-center justify-center rounded-lg border border-dashed p-6 text-center text-sm text-muted-foreground">
                    The server reports no open vulnerability findings.
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height={300}>
                    <PieChart>
                      <Pie
                        data={chartData.vulnerabilityDistribution}
                        cx="50%"
                        cy="50%"
                        labelLine={false}
                        label={(entry) => `${entry.name}: ${entry.value}`}
                        outerRadius={80}
                        fill="#8884d8"
                        dataKey="value"
                      >
                        {chartData.vulnerabilityDistribution.map((entry) => (
                          <Cell key={entry.name} fill={entry.color} />
                        ))}
                      </Pie>
                      <Tooltip />
                    </PieChart>
                  </ResponsiveContainer>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Compliance Status</CardTitle>
                <CardDescription>Requirements met by category</CardDescription>
              </CardHeader>
              <CardContent>
                {complianceByCategory.length === 0 ? (
                  <div className="flex h-[300px] items-center justify-center rounded-lg border border-dashed p-6 text-center text-sm text-muted-foreground">
                    The server reports no compliance frameworks to chart.
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height={300}>
                    <BarChart data={complianceByCategory}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="category" angle={-45} textAnchor="end" height={80} />
                      <YAxis />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="compliant" fill="#22c55e" />
                      <Bar dataKey="total" fill="#e5e7eb" />
                    </BarChart>
                  </ResponsiveContainer>
                )}
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <CardTitle>Recent Security Events</CardTitle>
              <CardDescription>Latest security-related activities</CardDescription>
            </CardHeader>
            <CardContent>
              {securityEvents.length === 0 ? (
                <div className="rounded-lg border border-dashed p-8 text-center text-sm text-muted-foreground">
                  The server has not reported any security events yet.
                </div>
              ) : (
                <ScrollArea className="h-[300px]">
                  <div className="space-y-4">
                    {securityEvents.slice(0, 5).map((event) => (
                      <div key={event.id} className="flex items-start space-x-4 rounded-lg border p-4">
                        <div className="flex-1 space-y-1">
                          <div className="flex items-center justify-between">
                            <p className="text-sm font-medium">{event.action}</p>
                            <Badge className={severityClass(event.severity)}>{event.severity}</Badge>
                          </div>
                          <p className="text-sm text-muted-foreground">{event.details}</p>
                          <div className="flex items-center gap-4 text-xs text-muted-foreground">
                            <span>{formatTimestamp(event.timestamp)}</span>
                            {event.user && <span>User: {event.user}</span>}
                            {event.ip && <span>IP: {event.ip}</span>}
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                </ScrollArea>
              )}
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="events" className="space-y-4">
          <SecurityEventsPanel
            events={securityEvents}
            onAcknowledge={acknowledgeEvent}
          />
        </TabsContent>

        <TabsContent value="compliance" className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle>Compliance Requirements</CardTitle>
              <CardDescription>Track and manage compliance with security standards</CardDescription>
            </CardHeader>
            <CardContent>
              {complianceRequirements.length === 0 ? (
                <div className="rounded-lg border border-dashed p-8 text-center text-sm text-muted-foreground">
                  The server reports no compliance requirements.
                </div>
              ) : (
                <div className="space-y-4">
                  {complianceRequirements.map((req) => (
                    <div key={req.id} className="rounded-lg border p-4">
                      <div className="flex items-start justify-between">
                        <div className="flex-1 space-y-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="font-medium">{req.name}</span>
                            <Badge className={severityClass(req.severity)}>{req.severity}</Badge>
                            <Badge variant={req.status === 'compliant' ? 'default' : 'destructive'}>
                              {req.status}
                            </Badge>
                          </div>
                          <p className="text-sm text-muted-foreground">{req.description}</p>
                          <div className="text-xs text-muted-foreground">
                            Category: {req.category} | Last checked: {formatTimestamp(req.lastChecked)}
                          </div>
                          {req.remediationSteps && (
                            <Alert className="mt-2">
                              <AlertTriangle className="h-4 w-4" />
                              <AlertTitle>Remediation Required</AlertTitle>
                              <AlertDescription>
                                <ul className="mt-2 list-inside list-disc">
                                  {req.remediationSteps.map((step, idx) => (
                                    <li key={idx}>{step}</li>
                                  ))}
                                </ul>
                              </AlertDescription>
                            </Alert>
                          )}
                          {req.evidence && (
                            <div className="mt-2 flex gap-2">
                              {req.evidence.map((file, idx) => (
                                <Badge key={idx} variant="secondary">
                                  <FileText className="mr-1 h-3 w-3" />
                                  {file}
                                </Badge>
                              ))}
                            </div>
                          )}
                        </div>
                        <div className="flex gap-2">
                          <Button
                            size="sm"
                            variant="outline"
                            disabled={!securityCapabilities.triggerComplianceChecks}
                            onClick={() => triggerComplianceCheck(req.id)}
                          >
                            <RefreshCw className="mr-1 h-4 w-4" />
                            {securityCapabilities.triggerComplianceChecks
                              ? 'Recheck'
                              : 'Recheck Unavailable'}
                          </Button>
                          <Button size="sm" variant="outline" onClick={() => setDetailRequirement(req)}>
                            <FileText className="mr-1 h-4 w-4" />
                            View Details
                          </Button>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="vulnerabilities" className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle>Vulnerability Management</CardTitle>
              <CardDescription>Scan and review security vulnerabilities</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="mb-6 flex flex-wrap gap-4">
                <Button onClick={() => handleRunScan('network')}>
                  <Zap className="mr-2 h-4 w-4" />
                  Network Scan
                </Button>
                <Button onClick={() => handleRunScan('application')}>
                  <Zap className="mr-2 h-4 w-4" />
                  Application Scan
                </Button>
                <Button onClick={() => handleRunScan('container')}>
                  <Zap className="mr-2 h-4 w-4" />
                  Container Scan
                </Button>
                <Button onClick={() => handleRunScan('infrastructure')}>
                  <Zap className="mr-2 h-4 w-4" />
                  Infrastructure Scan
                </Button>
              </div>

              {activeScan && (
                <div className="mb-4 rounded-lg border p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h4 className="font-medium">Scan {activeScan.scanId}</h4>
                      <p className="text-sm text-muted-foreground">
                        Live read-back of the scan the server started.
                      </p>
                    </div>
                    <Badge variant={activeScan.status === 'completed' ? 'default' : 'secondary'}>
                      {activeScan.status}
                    </Badge>
                  </div>
                  {activeScan.error && (
                    <Alert variant="destructive" className="mt-3">
                      <AlertTriangle className="h-4 w-4" />
                      <AlertTitle>Scan failed</AlertTitle>
                      <AlertDescription>{activeScan.error}</AlertDescription>
                    </Alert>
                  )}
                  {activeScan.status !== 'failed' && activeScan.findings.length === 0 && (
                    <p className="mt-3 text-sm text-muted-foreground">
                      {activeScan.status === 'completed'
                        ? 'The scan completed with no findings.'
                        : 'Waiting for the scan result...'}
                    </p>
                  )}
                  {activeScan.findings.length > 0 && (
                    <div className="mt-3 space-y-2">
                      <p className="text-sm font-medium">Findings</p>
                      {activeScan.findings.map((finding) => (
                        <div key={finding.id} className="rounded-lg bg-accent/50 p-3">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-sm font-medium">{finding.title}</span>
                            {finding.cve && <Badge variant="outline">{finding.cve}</Badge>}
                            <Badge className={severityClass(finding.severity)}>
                              {finding.severity}
                            </Badge>
                            {finding.exploitable && <Badge variant="destructive">Exploitable</Badge>}
                          </div>
                          <p className="text-xs text-muted-foreground">{finding.description}</p>
                          <p className="text-xs">Component: {finding.component}</p>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              <div className="space-y-4">
                {vulnerabilityScans.length === 0 ? (
                  <div className="rounded-lg border border-dashed p-8 text-center text-sm text-muted-foreground">
                    The server has no completed vulnerability scans. Start one above to read its findings.
                  </div>
                ) : (
                  vulnerabilityScans.map((scan) => (
                    <div key={scan.id} className="rounded-lg border p-4">
                      <div className="mb-4 flex items-center justify-between">
                        <div>
                          <h4 className="font-medium">{scan.target}</h4>
                          <p className="text-sm text-muted-foreground">
                            Type: {scan.type} | Status: {scan.status} | Started:{' '}
                            {formatTimestamp(scan.startTime)}
                          </p>
                        </div>
                        <Badge variant={scan.status === 'completed' ? 'default' : 'secondary'}>
                          {scan.status}
                        </Badge>
                      </div>

                      <div className="mb-4 grid grid-cols-5 gap-2">
                        {(
                          [
                            ['Critical', scan.vulnerabilities.critical, 'bg-red-100 text-red-600'],
                            ['High', scan.vulnerabilities.high, 'bg-orange-100 text-orange-600'],
                            ['Medium', scan.vulnerabilities.medium, 'bg-yellow-100 text-yellow-600'],
                            ['Low', scan.vulnerabilities.low, 'bg-green-100 text-green-600'],
                            ['Info', scan.vulnerabilities.info, 'bg-blue-100 text-blue-600'],
                          ] as const
                        ).map(([label, value, classes]) => (
                          <div key={label} className={`rounded p-2 text-center ${classes}`}>
                            <div className="text-2xl font-bold">{value}</div>
                            <div className="text-xs">{label}</div>
                          </div>
                        ))}
                      </div>

                      {scan.findings && scan.findings.length > 0 && (
                        <div className="space-y-2">
                          <p className="text-sm font-medium">Top Findings:</p>
                          {scan.findings.slice(0, 3).map((finding) => (
                            <div key={finding.id} className="rounded-lg bg-accent/50 p-3">
                              <div className="flex items-start justify-between">
                                <div className="space-y-1">
                                  <div className="flex flex-wrap items-center gap-2">
                                    <span className="text-sm font-medium">{finding.title}</span>
                                    {finding.cve && <Badge variant="outline">{finding.cve}</Badge>}
                                    <Badge className={severityClass(finding.severity)}>
                                      {finding.severity}
                                    </Badge>
                                    {finding.exploitable && (
                                      <Badge variant="destructive">Exploitable</Badge>
                                    )}
                                  </div>
                                  <p className="text-xs text-muted-foreground">{finding.description}</p>
                                  <p className="text-xs">Component: {finding.component}</p>
                                </div>
                                <Button
                                  size="sm"
                                  variant="outline"
                                  disabled={!securityCapabilities.remediateFindings}
                                  onClick={() => handleRemediateVulnerability(finding)}
                                >
                                  {securityCapabilities.remediateFindings
                                    ? 'Remediate'
                                    : 'Remediation Unavailable'}
                                </Button>
                              </div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  ))
                )}
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="incidents" className="space-y-4">
          <IncidentsPanel />
        </TabsContent>

        <TabsContent value="access" className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle>Access Control Policies</CardTitle>
              <CardDescription>Manage resource access and permissions</CardDescription>
            </CardHeader>
            <CardContent>
              <Alert>
                <AlertTriangle className="h-4 w-4" />
                <AlertTitle>Access-control policy management unavailable</AlertTitle>
                <AlertDescription>
                  The current backend exposes RBAC metadata but does not provide the
                  access-control policy management endpoints this view expects. Role and
                  permission administration below uses the live RBAC routes.
                </AlertDescription>
              </Alert>
            </CardContent>
          </Card>
          <RoleEditorPanel />
        </TabsContent>

        <TabsContent value="audit" className="space-y-4">
          <AuditLogsPanel
            onExport={() => handleExportReport('audit')}
            exportEnabled={securityCapabilities.exportSecurityReports}
          />
        </TabsContent>
      </Tabs>

      <Dialog
        open={detailRequirement !== null}
        onOpenChange={(open) => !open && setDetailRequirement(null)}
      >
        <DialogContent className="max-w-lg">
          <DialogHeader>
            <DialogTitle>Compliance requirement detail</DialogTitle>
            <DialogDescription>
              {detailRequirement ? detailRequirement.name : ''}
            </DialogDescription>
          </DialogHeader>
          {detailRequirement && (
            <div className="space-y-4">
              <dl className="grid grid-cols-1 gap-2 text-sm sm:grid-cols-2">
                <div>
                  <dt className="text-muted-foreground">Category</dt>
                  <dd className="font-medium">{detailRequirement.category}</dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Status</dt>
                  <dd className="font-medium">{detailRequirement.status}</dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Severity</dt>
                  <dd>
                    <Badge className={severityClass(detailRequirement.severity)}>
                      {detailRequirement.severity}
                    </Badge>
                  </dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Last checked</dt>
                  <dd className="font-medium">{formatTimestamp(detailRequirement.lastChecked)}</dd>
                </div>
                {detailRequirement.nextCheck && (
                  <div>
                    <dt className="text-muted-foreground">Next check</dt>
                    <dd className="font-medium">{formatTimestamp(detailRequirement.nextCheck)}</dd>
                  </div>
                )}
              </dl>
              <div>
                <p className="text-sm text-muted-foreground">Description</p>
                <p className="mt-1 text-sm">{detailRequirement.description}</p>
              </div>
              {detailRequirement.remediationSteps && (
                <div>
                  <p className="text-sm text-muted-foreground">Remediation steps</p>
                  <ul className="mt-1 list-inside list-disc text-sm">
                    {detailRequirement.remediationSteps.map((step, idx) => (
                      <li key={idx}>{step}</li>
                    ))}
                  </ul>
                </div>
              )}
              {detailRequirement.evidence && detailRequirement.evidence.length > 0 && (
                <div>
                  <p className="text-sm text-muted-foreground">Evidence</p>
                  <div className="mt-1 flex flex-wrap gap-2">
                    {detailRequirement.evidence.map((file, idx) => (
                      <Badge key={idx} variant="secondary">
                        {file}
                      </Badge>
                    ))}
                  </div>
                </div>
              )}
              <div className="flex justify-end">
                <Button variant="outline" onClick={() => setDetailRequirement(null)}>
                  Close
                </Button>
              </div>
            </div>
          )}
        </DialogContent>
      </Dialog>
    </div>
  );
};

// Every /api/security/* route is admin-only on the server. Other roles see an
// explanation and the data hooks are never mounted, so nothing is requested.
// The role is read after mount (the server render cannot see it), so both
// renders start from the same loading state.
const SecurityComplianceDashboard: React.FC = () => {
  const isAdmin = useRole(isAdminRole);

  if (isAdmin === undefined) {
    return (
      <div className="flex h-96 items-center justify-center" role="status">
        <p className="text-muted-foreground">Loading security dashboard...</p>
      </div>
    );
  }

  if (!isAdmin) {
    return (
      <div className="space-y-6 p-6">
        <div>
          <h1 className="text-3xl font-bold">Security &amp; Compliance</h1>
          <p className="text-muted-foreground">Monitor security posture and compliance status</p>
        </div>
        <Card className="max-w-2xl">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Shield className="h-5 w-5 text-muted-foreground" aria-hidden="true" />
              Administrators only
            </CardTitle>
            <CardDescription>{SECURITY_ADMIN_ONLY}</CardDescription>
          </CardHeader>
        </Card>
      </div>
    );
  }

  return <SecurityComplianceContent />;
};

export default SecurityComplianceDashboard;
