'use client';

import { useMemo, useState } from 'react';
import { Eye, Search } from 'lucide-react';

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
import { Input } from '@/components/ui/input';
import { ScrollArea } from '@/components/ui/scroll-area';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import type { SecurityEvent } from '@/lib/api/security';

import { formatTimestamp, severityClass, StatusIcon } from './securityPresentation';

interface SecurityEventsPanelProps {
  events: SecurityEvent[];
  onAcknowledge: (eventId: string) => Promise<void> | void;
}

const SEVERITIES = ['all', 'critical', 'high', 'medium', 'low', 'info'] as const;

function matchesSearch(event: SecurityEvent, query: string): boolean {
  const needle = query.trim().toLowerCase();
  if (!needle) return true;
  return [
    event.action,
    event.details,
    event.source,
    event.type,
    event.user,
    event.resource,
    event.ip,
    event.location,
  ]
    .filter((value): value is string => typeof value === 'string')
    .some((value) => value.toLowerCase().includes(needle));
}

export function SecurityEventsPanel({ events, onAcknowledge }: SecurityEventsPanelProps) {
  const [searchQuery, setSearchQuery] = useState('');
  const [filterSeverity, setFilterSeverity] = useState<string>('all');
  const [selectedEvent, setSelectedEvent] = useState<SecurityEvent | null>(null);
  const [acknowledging, setAcknowledging] = useState(false);

  const filteredEvents = useMemo(
    () =>
      events.filter(
        (event) =>
          (filterSeverity === 'all' || event.severity === filterSeverity) &&
          matchesSearch(event, searchQuery),
      ),
    [events, filterSeverity, searchQuery],
  );

  const handleAcknowledge = async () => {
    if (!selectedEvent) return;
    setAcknowledging(true);
    try {
      await onAcknowledge(selectedEvent.id);
      setSelectedEvent(null);
    } finally {
      setAcknowledging(false);
    }
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle>Security Events</CardTitle>
        <CardDescription>Monitor and investigate security events</CardDescription>
      </CardHeader>
      <CardContent>
        <div className="mb-4 flex flex-col gap-3 sm:flex-row">
          <div className="relative flex-1">
            <Search
              className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground"
              aria-hidden="true"
            />
            <Input
              placeholder="Search events..."
              aria-label="Search security events"
              value={searchQuery}
              onChange={(event) => setSearchQuery(event.target.value)}
              className="w-full pl-9"
            />
          </div>
          <Select value={filterSeverity} onValueChange={setFilterSeverity}>
            <SelectTrigger className="w-full sm:w-40" aria-label="Filter by severity">
              <SelectValue placeholder="Severity" />
            </SelectTrigger>
            <SelectContent>
              {SEVERITIES.map((severity) => (
                <SelectItem key={severity} value={severity}>
                  {severity === 'all' ? 'All Severities' : severity.charAt(0).toUpperCase() + severity.slice(1)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        <p className="mb-3 text-xs text-muted-foreground">
          Showing {filteredEvents.length} of {events.length} reported events
          {filterSeverity !== 'all' ? ` at ${filterSeverity} severity` : ''}.
        </p>

        <ScrollArea className="h-[500px]">
          <div className="space-y-2">
            {filteredEvents.length === 0 ? (
              <div className="rounded-lg border border-dashed p-8 text-center text-sm text-muted-foreground">
                {events.length === 0
                  ? 'The server has not reported any security events yet.'
                  : 'No events match the current search and severity filter.'}
              </div>
            ) : (
              filteredEvents.map((event) => (
                <div
                  key={event.id}
                  className="rounded-lg border p-4 transition-colors hover:bg-accent/50"
                >
                  <div className="flex items-start justify-between gap-3">
                    <div className="space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <StatusIcon status={event.result} />
                        <span className="font-medium">{event.action}</span>
                        <Badge className={severityClass(event.severity)}>{event.severity}</Badge>
                        <Badge variant="outline">{event.type}</Badge>
                        {event.acknowledged && <Badge variant="secondary">acknowledged</Badge>}
                      </div>
                      <p className="text-sm text-muted-foreground">{event.details}</p>
                      <div className="flex flex-wrap items-center gap-4 text-xs text-muted-foreground">
                        <span>{formatTimestamp(event.timestamp)}</span>
                        <span>Source: {event.source}</span>
                        {event.user && <span>User: {event.user}</span>}
                        {event.resource && <span>Resource: {event.resource}</span>}
                        {event.ip && <span>IP: {event.ip}</span>}
                        {event.location && <span>Location: {event.location}</span>}
                      </div>
                    </div>
                    <Button
                      size="sm"
                      variant="ghost"
                      aria-label={`View event ${event.action}`}
                      onClick={() => setSelectedEvent(event)}
                    >
                      <Eye className="h-4 w-4" />
                    </Button>
                  </div>
                </div>
              ))
            )}
          </div>
        </ScrollArea>
      </CardContent>

      <Dialog open={selectedEvent !== null} onOpenChange={(open) => !open && setSelectedEvent(null)}>
        <DialogContent className="max-w-lg">
          <DialogHeader>
            <DialogTitle>Security event detail</DialogTitle>
            <DialogDescription>
              Full record as reported by the canonical security API.
            </DialogDescription>
          </DialogHeader>
          {selectedEvent && (
            <div className="space-y-4">
              <dl className="grid grid-cols-1 gap-2 text-sm sm:grid-cols-2">
                <div>
                  <dt className="text-muted-foreground">Action</dt>
                  <dd className="font-medium">{selectedEvent.action}</dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Type</dt>
                  <dd className="font-medium">{selectedEvent.type}</dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Severity</dt>
                  <dd>
                    <Badge className={severityClass(selectedEvent.severity)}>
                      {selectedEvent.severity}
                    </Badge>
                  </dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Result</dt>
                  <dd className="font-medium">{selectedEvent.result}</dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Timestamp</dt>
                  <dd className="font-medium">{formatTimestamp(selectedEvent.timestamp)}</dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Source</dt>
                  <dd className="font-medium">{selectedEvent.source}</dd>
                </div>
                {selectedEvent.user && (
                  <div>
                    <dt className="text-muted-foreground">User</dt>
                    <dd className="font-medium">{selectedEvent.user}</dd>
                  </div>
                )}
                {selectedEvent.resource && (
                  <div>
                    <dt className="text-muted-foreground">Resource</dt>
                    <dd className="font-medium">{selectedEvent.resource}</dd>
                  </div>
                )}
                {selectedEvent.ip && (
                  <div>
                    <dt className="text-muted-foreground">IP</dt>
                    <dd className="font-medium">{selectedEvent.ip}</dd>
                  </div>
                )}
                {selectedEvent.location && (
                  <div>
                    <dt className="text-muted-foreground">Location</dt>
                    <dd className="font-medium">{selectedEvent.location}</dd>
                  </div>
                )}
                {selectedEvent.acknowledged_by && (
                  <div>
                    <dt className="text-muted-foreground">Acknowledged by</dt>
                    <dd className="font-medium">{selectedEvent.acknowledged_by}</dd>
                  </div>
                )}
              </dl>
              <div>
                <p className="text-sm text-muted-foreground">Details</p>
                <p className="mt-1 text-sm">{selectedEvent.details}</p>
              </div>
              <div className="flex justify-end gap-2">
                <Button variant="outline" onClick={() => setSelectedEvent(null)}>
                  Close
                </Button>
                <Button
                  onClick={handleAcknowledge}
                  disabled={selectedEvent.acknowledged || acknowledging}
                >
                  {selectedEvent.acknowledged
                    ? 'Acknowledged'
                    : acknowledging
                      ? 'Acknowledging...'
                      : 'Acknowledge'}
                </Button>
              </div>
            </div>
          )}
        </DialogContent>
      </Dialog>
    </Card>
  );
}

export default SecurityEventsPanel;
