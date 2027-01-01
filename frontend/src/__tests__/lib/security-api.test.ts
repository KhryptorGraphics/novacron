import securityAPI, {
} from '../../lib/api/security';

describe('securityAPI auth token handling', () => {
  const mockFetch = jest.fn();

  beforeEach(() => {
    mockFetch.mockReset();
    global.fetch = mockFetch as unknown as typeof fetch;
    window.localStorage.clear();
  });

  it('uses the canonical novacron_token for authorization', async () => {
    window.localStorage.setItem('authToken', 'legacy-token');
    window.localStorage.setItem('novacron_token', 'canonical-token');

    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: async () => ({ events: [], total: 0 }),
    });

    await securityAPI.getSecurityEvents();

    expect(mockFetch).toHaveBeenCalledWith(
      expect.any(String),
      expect.objectContaining({
        headers: expect.objectContaining({
          Authorization: 'Bearer canonical-token',
        }),
      }),
    );
  });

  it('calls the live event acknowledgement route on the canonical server', async () => {
    window.localStorage.setItem('novacron_token', 'canonical-token');
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: async () => ({ acknowledged: true }),
    });

    await securityAPI.acknowledgeSecurityEvent('event-1');

    expect(mockFetch).toHaveBeenCalledWith(
      expect.stringContaining('/api/security/events/event-1/acknowledge'),
      expect.objectContaining({
        method: 'POST',
      }),
    );
  });

  it('creates manual security incidents on the canonical server', async () => {
    window.localStorage.setItem('novacron_token', 'canonical-token');
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: async () => ({ incidentId: 'incident-1' }),
    });

    await expect(
      securityAPI.createSecurityIncident({
        title: 'Manual incident',
        description: 'Operator escalation',
        severity: 'high',
        type: 'manual',
      }),
    ).resolves.toEqual({ incidentId: 'incident-1' });

    expect(mockFetch).toHaveBeenCalledWith(
      expect.stringContaining('/api/security/incidents'),
      expect.objectContaining({
        method: 'POST',
      }),
    );
  });

  it('unwraps the incident envelope and maps its snake_case fields', async () => {
    window.localStorage.setItem('novacron_token', 'canonical-token');
    mockFetch.mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => ({
        incidents: [
          {
            id: 'manual-incident-1',
            title: 'Manual escalation',
            description: 'Operator opened an incident',
            status: 'open',
            severity: 'high',
            createdAt: '2026-12-04T09:00:00Z',
            source_ip: '192.0.2.10',
          },
        ],
        total: 1,
      }),
    });

    await expect(securityAPI.getSecurityIncidents()).resolves.toEqual([
      expect.objectContaining({
        id: 'manual-incident-1',
        status: 'open',
        severity: 'high',
        sourceIp: '192.0.2.10',
      }),
    ]);
  });

  it('maps the audit statistics wire shape', async () => {
    window.localStorage.setItem('novacron_token', 'canonical-token');
    mockFetch.mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => ({
        total_events: 7,
        events_by_type: { AUTH: 3, ACCESS: 4 },
        events_by_result: { SUCCESS: 6, DENIED: 1 },
        events_by_action: { READ: 7 },
        overallScore: 86,
        period: 'last_30_days',
      }),
    });

    await expect(securityAPI.getAuditStatistics()).resolves.toEqual({
      totalEvents: 7,
      eventsByType: { auth: 3, access: 4 },
      eventsByResult: { success: 6, denied: 1 },
      eventsByAction: { read: 7 },
      overallScore: 86,
      period: 'last_30_days',
    });
  });

  it('reports why the server refused a scan', async () => {
    mockFetch.mockResolvedValueOnce({
      ok: false,
      status: 400,
      text: async () => 'scan target is not accessible: stat /nope: no such file or directory\n',
    });

    await expect(securityAPI.startVulnerabilityScan('/nope', 'secrets')).rejects.toThrow(
      'scan target is not accessible: stat /nope: no such file or directory',
    );
  });

  it('lists the scans the server recorded, with their own targets, types and status', async () => {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => ({
        scans: [
          {
            scan_id: 'scan-2',
            status: 'failed',
            targets: ['/srv/app'],
            scan_types: ['filesystem'],
            started_at: '2026-12-04T09:00:00Z',
            completed_at: '2026-12-04T09:00:01Z',
            error: 'failed to access target',
          },
        ],
        vulnerabilities: [],
        summary: {},
        last_scan: null,
      }),
    });

    await expect(securityAPI.getVulnerabilityScans()).resolves.toEqual([
      {
        id: 'scan-2',
        targets: ['/srv/app'],
        scanTypes: ['filesystem'],
        status: 'failed',
        startTime: '2026-12-04T09:00:00Z',
        endTime: '2026-12-04T09:00:01Z',
        error: 'failed to access target',
        vulnerabilities: { critical: 0, high: 0, medium: 0, low: 0, info: 0 },
        findings: [],
      },
    ]);
  });

  it('keeps the compliance description and score the server sends', async () => {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => ({
        last_updated: '2026-12-04T09:00:00Z',
        frameworks: [
          {
            id: 'access-control',
            name: 'Access Control',
            status: 'partially_compliant',
            score: 84,
            description: '2 denied and 0 failed privileged actions were observed in the audit trail.',
          },
        ],
      }),
    });

    await expect(securityAPI.getComplianceRequirements()).resolves.toEqual([
      {
        id: 'access-control',
        name: 'Access Control',
        status: 'partial',
        score: 84,
        description: '2 denied and 0 failed privileged actions were observed in the audit trail.',
        lastChecked: '2026-12-04T09:00:00Z',
      },
    ]);
  });

  it('deletes a role through the live RBAC route and accepts the empty reply', async () => {
    window.localStorage.setItem('novacron_token', 'canonical-token');
    mockFetch.mockResolvedValueOnce({ ok: true, status: 204 });

    await expect(securityAPI.deleteRole('auditor')).resolves.toBeUndefined();

    expect(mockFetch).toHaveBeenCalledWith(
      expect.stringContaining('/api/security/rbac/roles/auditor'),
      expect.objectContaining({ method: 'DELETE' }),
    );
  });
});
