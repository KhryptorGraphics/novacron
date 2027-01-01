'use client';

import { useState } from 'react';
import { AlertTriangle, Loader2, Plus } from 'lucide-react';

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
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { ScrollArea } from '@/components/ui/scroll-area';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { Textarea } from '@/components/ui/textarea';
import { useSecurityIncidents } from '@/hooks/useSecurity';

import { formatTimestamp, severityClass, StatusIcon } from './securityPresentation';

type IncidentSeverity = 'critical' | 'high' | 'medium' | 'low';

const EMPTY_FORM = {
  title: '',
  description: '',
  severity: 'medium' as IncidentSeverity,
  type: 'manual',
  affectedSystems: '',
};

function statusVariant(status: string): 'default' | 'secondary' | 'destructive' | 'outline' {
  switch (status) {
    case 'open':
      return 'destructive';
    case 'investigating':
      return 'secondary';
    case 'resolved':
    case 'closed':
      return 'default';
    default:
      return 'outline';
  }
}

export function IncidentsPanel() {
  const { incidents, loading, error, refresh, createIncident } = useSecurityIncidents();
  const [dialogOpen, setDialogOpen] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [form, setForm] = useState(EMPTY_FORM);

  const submit = async () => {
    setFormError(null);
    if (!form.title.trim() || !form.description.trim()) {
      setFormError('A title and description are required to open an incident.');
      return;
    }
    setSubmitting(true);
    try {
      await createIncident({
        title: form.title.trim(),
        description: form.description.trim(),
        severity: form.severity,
        type: form.type.trim() || 'manual',
        affectedSystems: form.affectedSystems
          .split(',')
          .map((system) => system.trim())
          .filter(Boolean),
      });
      setForm(EMPTY_FORM);
      setDialogOpen(false);
    } catch (err) {
      setFormError(err instanceof Error ? err.message : 'Failed to open the incident.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Card>
      <CardHeader className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
        <div>
          <CardTitle>Security Incidents</CardTitle>
          <CardDescription>
            Active threats, denied operations and manual escalations recorded in the canonical audit trail.
          </CardDescription>
        </div>
        <Button onClick={() => setDialogOpen(true)}>
          <Plus className="mr-2 h-4 w-4" />
          New Incident
        </Button>
      </CardHeader>
      <CardContent className="space-y-4">
        {error && (
          <Alert variant="destructive">
            <AlertTriangle className="h-4 w-4" />
            <AlertTitle>Incidents unavailable</AlertTitle>
            <AlertDescription className="flex items-center justify-between gap-3">
              <span>{error}</span>
              <Button size="sm" variant="outline" onClick={() => void refresh()}>
                Retry
              </Button>
            </AlertDescription>
          </Alert>
        )}

        {loading ? (
          <div className="flex items-center text-sm text-muted-foreground">
            <Loader2 className="mr-2 h-4 w-4 animate-spin" />
            Loading incidents...
          </div>
        ) : null}

        {!loading && !error && incidents.length === 0 ? (
          <div className="rounded-lg border border-dashed p-8 text-center text-sm text-muted-foreground">
            No security incidents are open. The server reports none in its current threat and audit state.
          </div>
        ) : null}

        {incidents.length > 0 ? (
          <ScrollArea className="h-[500px]">
            <div className="space-y-2">
              {incidents.map((incident) => (
                <div key={incident.id} className="rounded-lg border p-4">
                  <div className="flex flex-wrap items-center gap-2">
                    <StatusIcon status={incident.status} />
                    <span className="font-medium">{incident.title}</span>
                    <Badge className={severityClass(incident.severity)}>{incident.severity}</Badge>
                    <Badge variant={statusVariant(incident.status)}>{incident.status}</Badge>
                  </div>
                  {incident.description && (
                    <p className="mt-1 text-sm text-muted-foreground">{incident.description}</p>
                  )}
                  <div className="mt-2 flex flex-wrap gap-4 text-xs text-muted-foreground">
                    <span>{formatTimestamp(incident.createdAt)}</span>
                    {incident.source && <span>Source: {incident.source}</span>}
                    {incident.user && <span>User: {incident.user}</span>}
                    {incident.sourceIp && <span>IP: {incident.sourceIp}</span>}
                    {incident.target && <span>Target: {incident.target}</span>}
                    {incident.type && <span>Type: {incident.type}</span>}
                    {incident.affectedSystems && (
                      <span>Affected: {incident.affectedSystems.join(', ')}</span>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </ScrollArea>
        ) : null}
      </CardContent>

      <Dialog open={dialogOpen} onOpenChange={setDialogOpen}>
        <DialogContent className="max-w-lg">
          <DialogHeader>
            <DialogTitle>Open a security incident</DialogTitle>
            <DialogDescription>
              The incident is written to the canonical audit trail with the status open.
            </DialogDescription>
          </DialogHeader>
          <div className="space-y-4">
            {formError && (
              <Alert variant="destructive">
                <AlertTriangle className="h-4 w-4" />
                <AlertTitle>Incident not recorded</AlertTitle>
                <AlertDescription>{formError}</AlertDescription>
              </Alert>
            )}
            <div className="space-y-2">
              <Label htmlFor="incident-title">Title</Label>
              <Input
                id="incident-title"
                value={form.title}
                onChange={(event) => setForm((current) => ({ ...current, title: event.target.value }))}
                placeholder="Suspicious login burst on the control plane"
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="incident-description">Description</Label>
              <Textarea
                id="incident-description"
                value={form.description}
                onChange={(event) =>
                  setForm((current) => ({ ...current, description: event.target.value }))
                }
                placeholder="What was observed, and what was already done about it."
              />
            </div>
            <div className="grid gap-4 sm:grid-cols-2">
              <div className="space-y-2">
                <Label htmlFor="incident-severity">Severity</Label>
                <Select
                  value={form.severity}
                  onValueChange={(value) =>
                    setForm((current) => ({ ...current, severity: value as IncidentSeverity }))
                  }
                >
                  <SelectTrigger id="incident-severity">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="critical">Critical</SelectItem>
                    <SelectItem value="high">High</SelectItem>
                    <SelectItem value="medium">Medium</SelectItem>
                    <SelectItem value="low">Low</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div className="space-y-2">
                <Label htmlFor="incident-type">Type</Label>
                <Input
                  id="incident-type"
                  value={form.type}
                  onChange={(event) => setForm((current) => ({ ...current, type: event.target.value }))}
                  placeholder="manual"
                />
              </div>
            </div>
            <div className="space-y-2">
              <Label htmlFor="incident-systems">Affected systems</Label>
              <Input
                id="incident-systems"
                value={form.affectedSystems}
                onChange={(event) =>
                  setForm((current) => ({ ...current, affectedSystems: event.target.value }))
                }
                placeholder="api-server, node-a (comma separated)"
              />
            </div>
            <div className="flex justify-end gap-2">
              <Button variant="outline" onClick={() => setDialogOpen(false)} disabled={submitting}>
                Cancel
              </Button>
              <Button onClick={submit} disabled={submitting}>
                {submitting ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : null}
                Open Incident
              </Button>
            </div>
          </div>
        </DialogContent>
      </Dialog>
    </Card>
  );
}

export default IncidentsPanel;
