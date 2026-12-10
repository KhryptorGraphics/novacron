'use client';

import { useMemo, useState } from 'react';
import { AlertTriangle, Download, Loader2, Search } from 'lucide-react';

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { ScrollArea } from '@/components/ui/scroll-area';
import { useAuditTrail } from '@/hooks/useSecurity';
import type { SecurityEvent } from '@/lib/api/security';

import { formatTimestamp } from './securityPresentation';

interface AuditLogsPanelProps {
  onExport: () => void;
  exportEnabled: boolean;
}

function matchesAuditSearch(event: SecurityEvent, query: string): boolean {
  const needle = query.trim().toLowerCase();
  if (!needle) return true;
  return [event.action, event.details, event.source, event.user, event.type, event.result, event.ip]
    .filter((value): value is string => typeof value === 'string')
    .some((value) => value.toLowerCase().includes(needle));
}

export function AuditLogsPanel({ onExport, exportEnabled }: AuditLogsPanelProps) {
  const { events, statistics, loading, error, refresh } = useAuditTrail();
  const [searchQuery, setSearchQuery] = useState('');

  const filteredEvents = useMemo(
    () => events.filter((event) => matchesAuditSearch(event, searchQuery)),
    [events, searchQuery],
  );

  const resultCounts = statistics?.eventsByResult ?? {};
  const deniedCount = Number(resultCounts.denied || 0);
  const failureCount = Number(resultCounts.failure || 0);
  const successCount = Number(resultCounts.success || 0);

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm font-medium">Audit events</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{statistics ? statistics.totalEvents : '—'}</div>
            <p className="text-xs text-muted-foreground">Window: {statistics?.period ?? 'unavailable'}</p>
          </CardContent>
        </Card>
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm font-medium">Success rate</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{statistics ? `${statistics.overallScore}%` : '—'}</div>
            <p className="text-xs text-muted-foreground">
              {successCount} successful of {statistics?.totalEvents ?? 0} events
            </p>
          </CardContent>
        </Card>
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm font-medium">Denied</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{deniedCount}</div>
            <p className="text-xs text-muted-foreground">Authorization denials recorded</p>
          </CardContent>
        </Card>
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm font-medium">Failures</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{failureCount}</div>
            <p className="text-xs text-muted-foreground">Operations that reported failure</p>
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          <div>
            <CardTitle>Audit Logs</CardTitle>
            <CardDescription>Comprehensive audit trail of all system activities</CardDescription>
          </div>
          <Button variant="outline" disabled={!exportEnabled} onClick={onExport}>
            <Download className="mr-2 h-4 w-4" />
            {exportEnabled ? 'Export Logs' : 'Export Unavailable'}
          </Button>
        </CardHeader>
        <CardContent className="space-y-4">
          {error && (
            <Alert variant="destructive">
              <AlertTriangle className="h-4 w-4" />
              <AlertTitle>Audit trail unavailable</AlertTitle>
              <AlertDescription className="flex items-center justify-between gap-3">
                <span>{error}</span>
                <Button size="sm" variant="outline" onClick={() => void refresh()}>
                  Retry
                </Button>
              </AlertDescription>
            </Alert>
          )}

          <div className="relative">
            <Search
              className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground"
              aria-hidden="true"
            />
            <Input
              placeholder="Search audit logs..."
              aria-label="Search audit logs"
              value={searchQuery}
              onChange={(event) => setSearchQuery(event.target.value)}
              className="w-full pl-9"
            />
          </div>

          <p className="text-xs text-muted-foreground">
            Showing {filteredEvents.length} of {events.length} audit events.
          </p>

          {loading ? (
            <div className="flex items-center text-sm text-muted-foreground">
              <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              Loading audit events...
            </div>
          ) : null}

          {!loading && !error && events.length === 0 ? (
            <div className="rounded-lg border border-dashed p-8 text-center text-sm text-muted-foreground">
              The server has not recorded any audit events yet.
            </div>
          ) : null}

          {!loading && events.length > 0 ? (
            <ScrollArea className="h-[420px]">
              <div className="space-y-2">
                {filteredEvents.length === 0 ? (
                  <div className="rounded-lg border border-dashed p-8 text-center text-sm text-muted-foreground">
                    No audit events match the current search.
                  </div>
                ) : (
                  filteredEvents.map((event) => (
                    <div key={event.id} className="rounded-lg border p-4">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-medium">{event.action}</span>
                          <Badge variant="outline">{event.type}</Badge>
                          <Badge variant={event.result === 'failure' ? 'destructive' : 'secondary'}>
                            {event.result}
                          </Badge>
                        </div>
                        <span className="text-xs text-muted-foreground">
                          {formatTimestamp(event.timestamp)}
                        </span>
                      </div>
                      <p className="mt-1 text-sm text-muted-foreground">{event.details}</p>
                      <div className="mt-2 flex flex-wrap gap-4 text-xs text-muted-foreground">
                        <span>Source: {event.source}</span>
                        <span>User: {event.user || 'system'}</span>
                        {event.ip && <span>IP: {event.ip}</span>}
                      </div>
                    </div>
                  ))
                )}
              </div>
            </ScrollArea>
          ) : null}
        </CardContent>
      </Card>
    </div>
  );
}

export default AuditLogsPanel;
