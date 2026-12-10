'use client';

import { useCallback, useMemo, useState } from 'react';
import useWebSocket from 'react-use-websocket';
import { ScrollText, Trash2 } from 'lucide-react';

import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { ScrollArea } from '@/components/ui/scroll-area';
import { StatusIndicator } from '@/components/ui/status-indicator';
import { buildLogStreamUrl, filterLogs, type LogEntry } from '@/lib/api/ops';

// A stream is bounded: a long-lived admin tab must not grow without limit.
const MAX_ENTRIES = 500;

const LEVELS = ['', 'debug', 'info', 'warn', 'error'] as const;

const LEVEL_BADGE: Record<string, 'default' | 'secondary' | 'success' | 'destructive' | 'outline'> = {
  debug: 'outline',
  info: 'secondary',
  warn: 'default',
  warning: 'default',
  error: 'destructive',
};

function connectionState(readyState: number): { variant: 'success' | 'pending' | 'error' | 'neutral'; label: string } {
  switch (readyState) {
    case 1:
      return { variant: 'success', label: 'connected' };
    case 0:
      return { variant: 'pending', label: 'connecting' };
    case 2:
      return { variant: 'pending', label: 'closing' };
    default:
      return { variant: 'error', label: 'disconnected' };
  }
}

export default function LogsViewerPanel() {
  const [level, setLevel] = useState('');
  const [components, setComponents] = useState('');
  const [entries, setEntries] = useState<LogEntry[]>([]);

  const url = useMemo(() => buildLogStreamUrl(level, components), [level, components]);

  // Token travels via the Sec-WebSocket-Protocol handshake (browsers cannot
  // set an Authorization header on a WS upgrade), as in MonitoringDashboard.
  const wsAuthToken = typeof window !== 'undefined' ? localStorage.getItem('novacron_token') : null;
  const protocolsOpt = wsAuthToken ? { protocols: ['bearer', wsAuthToken] } : {};

  const { readyState } = useWebSocket(url, {
    ...protocolsOpt,
    shouldReconnect: () => true,
    onMessage: (event) => {
      try {
        const entry = JSON.parse(event.data) as LogEntry;
        if (entry && typeof entry.message === 'string') {
          setEntries((current) => [...current, entry].slice(-MAX_ENTRIES));
        }
      } catch {
        // A malformed frame is dropped rather than breaking the stream.
      }
    },
  });

  const visible = filterLogs(entries, { level, components });
  const connection = connectionState(readyState);

  const clear = useCallback(() => setEntries([]), []);

  return (
    <Card>
      <CardHeader className="flex flex-col gap-3 md:flex-row md:items-start md:justify-between">
        <div>
          <CardTitle>Live logs</CardTitle>
          <CardDescription>
            api-server log entries at or above LOG_STREAM_LEVEL, streamed over /api/ws/logs. Best
            effort: a slow client is disconnected rather than buffered without bound.
          </CardDescription>
        </div>
        <div className="flex items-center gap-3">
          <StatusIndicator variant={connection.variant} size="sm">
            {connection.label}
          </StatusIndicator>
          <Button variant="outline" size="sm" onClick={clear} disabled={entries.length === 0}>
            <Trash2 className="mr-1 h-3 w-3" />
            Clear
          </Button>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="grid gap-4 md:grid-cols-2">
          <div className="space-y-2">
            <span className="text-sm font-medium">Minimum level</span>
            <div className="flex flex-wrap gap-1" role="group" aria-label="Minimum log level">
              {LEVELS.map((value) => (
                <Button
                  key={value || 'all'}
                  type="button"
                  size="sm"
                  variant={level === value ? 'default' : 'outline'}
                  aria-pressed={level === value}
                  onClick={() => setLevel(value)}
                >
                  {value || 'All'}
                </Button>
              ))}
            </div>
          </div>
          <div className="space-y-2">
            <Label htmlFor="log-components">Components (comma separated, optional)</Label>
            <Input
              id="log-components"
              value={components}
              onChange={(event) => setComponents(event.target.value)}
              placeholder="api-server"
            />
          </div>
        </div>

        {!url ? (
          <p className="text-sm text-muted-foreground">
            The log stream is not served by this deployment.
          </p>
        ) : visible.length === 0 ? (
          <p className="flex items-center text-sm text-muted-foreground">
            <ScrollText className="mr-2 h-4 w-4" />
            {entries.length === 0
              ? 'No log entries yet. Entries appear here as the api-server logs them at or above LOG_STREAM_LEVEL.'
              : 'No entries match the current level and component filters.'}
          </p>
        ) : (
          <ScrollArea className="h-96 rounded-md border" role="log" aria-live="polite" aria-label="Live api-server logs">
            <ol className="divide-y text-xs">
              {visible.map((entry, index) => (
                <li key={`${entry.timestamp}-${index}`} className="flex gap-3 p-2">
                  <span className="shrink-0 font-mono text-muted-foreground">
                    {new Date(entry.timestamp).toLocaleTimeString()}
                  </span>
                  <Badge variant={LEVEL_BADGE[(entry.level || '').toLowerCase()] ?? 'outline'}>
                    {entry.level || 'log'}
                  </Badge>
                  <span className="shrink-0 font-mono text-muted-foreground">{entry.component || entry.source}</span>
                  <span className="break-all">{entry.message}</span>
                </li>
              ))}
            </ol>
          </ScrollArea>
        )}
        <p className="text-xs text-muted-foreground">
          Showing {visible.length} of the last {entries.length} received entries, newest last.
        </p>
      </CardContent>
    </Card>
  );
}
