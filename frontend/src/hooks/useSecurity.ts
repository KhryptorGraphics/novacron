'use client';

import { useState, useEffect, useCallback, useRef } from 'react';
import { securityAPI, SecurityEvent, ComplianceRequirement, VulnerabilityScan, SecurityMetrics, ThreatTrend, ComplianceByCategory } from '@/lib/api/security';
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
      setEvents(response.events);
      setTotal(response.total);
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Failed to fetch security events';
      setError(errorMessage);
      setEvents([]);
      setTotal(0);
    } finally {
      setLoading(false);
    }
  }, [allowed]);

  const acknowledgeEvent = useCallback(async (eventId: string) => {
    try {
      await securityAPI.acknowledgeSecurityEvent(eventId);
      toast({
        title: 'Event Acknowledged',
        description: 'Security event has been acknowledged',
      });
      // Refresh events
      fetchEvents();
    } catch (err) {
      toast({
        title: 'Error',
        description: 'Failed to acknowledge security event',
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

  const startScan = useCallback(async (target: string, scanType: string) => {
    try {
      const response = await securityAPI.startVulnerabilityScan(target, scanType);
      toast({
        title: 'Scan Started',
        description: `Vulnerability scan ${response.scanId} has been initiated`,
      });
      // Refresh scans
      fetchScans();
    } catch (err) {
      toast({
        title: 'Error',
        description: 'Failed to start vulnerability scan',
        variant: 'destructive',
      });
    }
  }, [fetchScans, toast]);

  useEffect(() => {
    if (!allowed) return;
    void fetchScans();
  }, [fetchScans, allowed]);

  return {
    restricted,
    scans,
    loading: loading && !restricted,
    error,
    fetchScans,
    startScan,
  };
}

export function useSecurityMetrics(autoRefresh = true, refreshInterval = 60000) {
  const [metrics, setMetrics] = useState<SecurityMetrics | null>(null);
  const [threatTrends, setThreatTrends] = useState<ThreatTrend[]>([]);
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
      const [metricsData, trendsData] = await Promise.all([
        securityAPI.getSecurityMetrics(),
        securityAPI.getThreatTrends()
      ]);
      setMetrics(metricsData);
      setThreatTrends(trendsData);
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Failed to fetch security metrics';
      setError(errorMessage);
      setMetrics(null);
      setThreatTrends([]);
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
    threatTrends,
    loading: loading && !restricted,
    error,
    fetchMetrics,
  };
}
