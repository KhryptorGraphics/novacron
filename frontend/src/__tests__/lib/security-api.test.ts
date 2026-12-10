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
