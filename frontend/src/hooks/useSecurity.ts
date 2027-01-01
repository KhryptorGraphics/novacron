'use client';

import { useState, useEffect, useCallback, useRef } from 'react';
import {
  securityAPI,
  SecurityEvent,
  ComplianceRequirement,
  VulnerabilityScan,
  SecurityMetrics,
  ComplianceByCategory,
  SecurityIncident,
  AuditStatistics,
  ScanReadback,
  SecurityRoleDefinition,
  SecurityPermissionDefinition,
} from '@/lib/api/security';
import { useToast } from '@/components/ui/use-toast';
import { isAdminRole, useRole } from '@/lib/roles';

// The server limits every /api/security/* route to admin/super-admin. For any
// other role these hooks issue no request, report `restricted: true` and stop
// loading, so callers can show SECURITY_ADMIN_ONLY instead of a 403. Until the
// role is known (after mount) they stay loading and request nothing.
function useSecurityAccess(): boolean | undefined {
  return useRole(isAdminRole);
}

export function useSecurityEvents(autoRefresh = true, refreshInterval = 30000) {
  const [events, setEvents] = useState<SecurityEvent[]>([]);
  const [total, setTotal] = useState(0);
  const allowed = useSecurityAccess();
  const restricted = allowed === false;
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const { toast } = useToast();
  const intervalRef = useRef<NodeJS.Timeout | undefined>(undefined);
  // Events pushed over the live channel are held here so a REST refresh that
  // lands after them does not discard what the socket already delivered.
  const streamedRef = useRef<SecurityEvent[]>([]);

  const fetchEvents = useCallback(async (
    limit = 100,
    offset = 0,
    severity?: string,
    type?: string,
    timeRange?: string
  ) => {
    if (!allowed) return;
    try {
      setLoading(true);
      setError(null);
      const response = await securityAPI.getSecurityEvents(limit, offset, severity, type, timeRange);
      const serverEvents = Array.isArray(response.events) ? response.events : [];
      const serverIds = new Set(serverEvents.map((event) => event.id));
      const streamedOnly = streamedRef.current.filter((event) => !serverIds.has(event.id));
      setEvents([...streamedOnly, ...serverEvents].slice(0, 200));
      setTotal(response.total + streamedOnly.length);
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Failed to fetch security events';
      setError(errorMessage);
      setEvents(streamedRef.current);
      setTotal(streamedRef.current.length);
    } finally {
      setLoading(false);
    }
  }, [allowed]);

  // ingestEvents merges events pushed over the live security channel into the
  // current list without a refetch. Ids are deduplicated so a re-delivered
  // message does not render twice.
  const ingestEvents = useCallback((incoming: SecurityEvent[]) => {
    if (incoming.length === 0) return;
    const streamed = streamedRef.current;
    const knownStreamed = new Set(streamed.map((event) => event.id));
    const fresh = incoming.filter((event) => !knownStreamed.has(event.id));
    if (fresh.length > 0) {
      streamedRef.current = [...fresh, ...streamed].slice(0, 200);
    }
    setEvents((current) => {
      const known = new Set(current.map((event) => event.id));
      const add = incoming.filter((event) => !known.has(event.id));
      return add.length > 0 ? [...add, ...current].slice(0, 200) : current;
    });
  }, []);

  const acknowledgeEvent = useCallback(async (eventId: string) => {
    try {
      await securityAPI.acknowledgeSecurityEvent(eventId);
      toast({
        title: 'Event Acknowledged',
        description: 'Security event has been acknowledged',
      });
      // Events known only from the live channel are not in the REST list.
      const mark = (list: SecurityEvent[]) =>
        list.map((event) => (event.id === eventId ? { ...event, acknowledged: true } : event));
      streamedRef.current = mark(streamedRef.current);
      setEvents(mark);
      // Refresh events
      fetchEvents();
    } catch (err) {
      toast({
        title: 'Error',
        description: err instanceof Error ? err.message : 'Failed to acknowledge security event',
        variant: 'destructive',
      });
    }
  }, [fetchEvents, toast]);

  useEffect(() => {
    if (!allowed) return undefined;
    fetchEvents();

    if (autoRefresh) {
      intervalRef.current = setInterval(() => {
        fetchEvents();
      }, refreshInterval);
    }

    return () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
      }
    };
  }, [fetchEvents, autoRefresh, refreshInterval, allowed]);

  return {
    restricted,
    events,
    total,
    loading: loading && !restricted,
    error,
    fetchEvents,
    ingestEvents,
    acknowledgeEvent,
  };
}

export function useCompliance() {
  const [requirements, setRequirements] = useState<ComplianceRequirement[]>([]);
  const [categoryBreakdown, setCategoryBreakdown] = useState<ComplianceByCategory[]>([]);
  const allowed = useSecurityAccess();
  const restricted = allowed === false;
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const { toast } = useToast();

  const fetchRequirements = useCallback(async () => {
    if (!allowed) return;
    try {
      setLoading(true);
      setError(null);
      const [requirementsData, categoryData] = await Promise.all([
        securityAPI.getComplianceRequirements(),
        securityAPI.getComplianceByCategory()
      ]);
      setRequirements(requirementsData);
      setCategoryBreakdown(categoryData);
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Failed to fetch compliance data';
      setError(errorMessage);
      setRequirements([]);
      setCategoryBreakdown([]);
    } finally {
      setLoading(false);
    }
  }, [allowed]);

  const triggerComplianceCheck = useCallback(async (requirementId?: string) => {
    try {
      const response = await securityAPI.triggerComplianceCheck(requirementId);
      toast({
        title: 'Compliance Check Started',
        description: `Check job ${response.jobId} has been initiated`,
      });
      // Refresh after a delay
      setTimeout(fetchRequirements, 2000);
    } catch (err) {
      toast({
        title: 'Error',
        description: 'Failed to start compliance check',
        variant: 'destructive',
      });
    }
  }, [fetchRequirements, toast]);

  useEffect(() => {
    if (!allowed) return;
    void fetchRequirements();
  }, [fetchRequirements, allowed]);

  return {
    restricted,
    requirements,
    categoryBreakdown,
    loading: loading && !restricted,
    error,
    fetchRequirements,
    triggerComplianceCheck,
  };
}

export function useVulnerabilityScans() {
  const [scans, setScans] = useState<VulnerabilityScan[]>([]);
  const [activeScan, setActiveScan] = useState<ScanReadback | null>(null);
  const allowed = useSecurityAccess();
  const restricted = allowed === false;
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const { toast } = useToast();

  const fetchScans = useCallback(async () => {
    if (!allowed) return;
    try {
      setLoading(true);
      setError(null);
      const scansData = await securityAPI.getVulnerabilityScans();
      setScans(scansData);
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Failed to fetch vulnerability scans';
      setError(errorMessage);
      setScans([]);
    } finally {
      setLoading(false);
    }
  }, [allowed]);

  const pollScanResult = useCallback(async (scanId: string) => {
    const deadline = Date.now() + 60_000;
    while (Date.now() < deadline) {
      try {
        const result = await securityAPI.getScanResult(scanId);
        setActiveScan(result);
        if (result.status === 'completed' || result.status === 'failed') {
          fetchScans();
          return;
        }
      } catch (err) {
        setActiveScan({
          scanId,
          status: 'failed',
          findings: [],
          error: err instanceof Error ? err.message : 'Failed to read the scan result',
        });
        return;
      }
      await new Promise((resolve) => setTimeout(resolve, 2000));
    }
    setActiveScan((current) =>
      current && current.scanId === scanId
        ? { ...current, status: 'failed', error: 'Scan result was not reported within 60 seconds.' }
        : current,
    );
  }, [fetchScans]);

  const startScan = useCallback(async (target: string, scanType: string) => {
    try {
      const response = await securityAPI.startVulnerabilityScan(target, scanType);
      setActiveScan({ scanId: response.scanId, status: 'started', findings: [] });
      toast({
        title: 'Scan Started',
        description: `Vulnerability scan ${response.scanId} has been initiated`,
      });
      void pollScanResult(response.scanId);
      // Refresh the completed scan history as well.
      fetchScans();
    } catch (err) {
      toast({
        title: 'Scan not started',
        description: err instanceof Error ? err.message : 'Failed to start vulnerability scan',
        variant: 'destructive',
      });
    }
  }, [fetchScans, pollScanResult, toast]);

  useEffect(() => {
    if (!allowed) return;
    void fetchScans();
  }, [fetchScans, allowed]);

  return {
    restricted,
    scans,
    activeScan,
    loading: loading && !restricted,
    error,
    fetchScans,
    startScan,
  };
}

export function useAuditTrail() {
  const [events, setEvents] = useState<SecurityEvent[]>([]);
  const [statistics, setStatistics] = useState<AuditStatistics | null>(null);
  const allowed = useSecurityAccess();
  const restricted = allowed === false;
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const fetchAudit = useCallback(async () => {
    if (!allowed) return;
    try {
      setLoading(true);
      setError(null);
      const [trail, stats] = await Promise.all([
        securityAPI.getAuditTrail(100, 0),
        securityAPI.getAuditStatistics(),
      ]);
      setEvents(trail.events);
      setStatistics(stats);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch audit events');
      setEvents([]);
      setStatistics(null);
    } finally {
      setLoading(false);
    }
  }, [allowed]);

  useEffect(() => {
    if (!allowed) return;
    void fetchAudit();
  }, [fetchAudit, allowed]);

  return {
    restricted,
    events,
    statistics,
    loading: loading && !restricted,
    error,
    refresh: fetchAudit,
  };
}

export function useSecurityIncidents() {
  const [incidents, setIncidents] = useState<SecurityIncident[]>([]);
  const allowed = useSecurityAccess();
  const restricted = allowed === false;
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const { toast } = useToast();

  const fetchIncidents = useCallback(async () => {
    if (!allowed) return;
    try {
      setLoading(true);
      setError(null);
      setIncidents(await securityAPI.getSecurityIncidents());
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch security incidents');
      setIncidents([]);
    } finally {
      setLoading(false);
    }
  }, [allowed]);

  const createIncident = useCallback(async (incident: {
    title: string;
    description: string;
    severity: 'critical' | 'high' | 'medium' | 'low';
    type: string;
    affectedSystems?: string[];
  }) => {
    const response = await securityAPI.createSecurityIncident(incident);
    toast({
      title: 'Incident recorded',
      description: `Incident ${response.incidentId} is open in the canonical audit trail.`,
    });
    await fetchIncidents();
    return response;
  }, [fetchIncidents, toast]);

  useEffect(() => {
    if (!allowed) return;
    void fetchIncidents();
  }, [fetchIncidents, allowed]);

  return {
    restricted,
    incidents,
    loading: loading && !restricted,
    error,
    refresh: fetchIncidents,
    createIncident,
  };
}

export function useRbacCatalog() {
  const [roles, setRoles] = useState<SecurityRoleDefinition[]>([]);
  const [permissions, setPermissions] = useState<SecurityPermissionDefinition[]>([]);
  const allowed = useSecurityAccess();
  const restricted = allowed === false;
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const fetchCatalog = useCallback(async () => {
    if (!allowed) return;
    try {
      setLoading(true);
      setError(null);
      const [roleDefinitions, permissionDefinitions] = await Promise.all([
        securityAPI.getRoles(),
        securityAPI.getPermissions(),
      ]);
      setRoles(roleDefinitions);
      setPermissions(permissionDefinitions);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch the RBAC catalog');
      setRoles([]);
      setPermissions([]);
    } finally {
      setLoading(false);
    }
  }, [allowed]);

  useEffect(() => {
    if (!allowed) return;
    void fetchCatalog();
  }, [fetchCatalog, allowed]);

  return {
    restricted,
    roles,
    permissions,
    loading: loading && !restricted,
    error,
    refresh: fetchCatalog,
  };
}

export function useSecurityMetrics(autoRefresh = true, refreshInterval = 60000) {
  const [metrics, setMetrics] = useState<SecurityMetrics | null>(null);
  const allowed = useSecurityAccess();
  const restricted = allowed === false;
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const intervalRef = useRef<NodeJS.Timeout | undefined>(undefined);

  const fetchMetrics = useCallback(async () => {
    if (!allowed) return;
    try {
      setLoading(true);
      setError(null);
      setMetrics(await securityAPI.getSecurityMetrics());
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Failed to fetch security metrics';
      setError(errorMessage);
      setMetrics(null);
    } finally {
      setLoading(false);
    }
  }, [allowed]);

  useEffect(() => {
    if (!allowed) return undefined;
    fetchMetrics();

    if (autoRefresh) {
      intervalRef.current = setInterval(() => {
        fetchMetrics();
      }, refreshInterval);
    }

    return () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
      }
    };
  }, [fetchMetrics, autoRefresh, refreshInterval, allowed]);

  return {
    restricted,
    metrics,
    loading: loading && !restricted,
    error,
    fetchMetrics,
  };
}
