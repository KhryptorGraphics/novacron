import {
  deriveSecurityPosture,
  normalizeStreamEvent,
  type SecurityEvent,
  type SecurityMetrics,
} from '../../lib/api/security';

const metrics: SecurityMetrics = {
  securityScore: 70,
  complianceScore: 80,
  threatLevel: 'low',
  activeThreats: 0,
  blockedThreats: 0,
  vulnerabilityCount: { critical: 0, high: 0, medium: 0, low: 0, info: 0 },
};

function event(overrides: Partial<SecurityEvent>): SecurityEvent {
  return {
    id: 'evt',
    timestamp: '2026-12-04T10:00:00Z',
    type: 'auth',
    severity: 'low',
    source: 'api-server',
    action: 'action',
    result: 'success',
    details: 'details',
    ...overrides,
  };
}

describe('deriveSecurityPosture', () => {
  it('omits axes that have no live samples instead of inventing a score', () => {
    expect(deriveSecurityPosture(metrics, [])).toEqual([
      { metric: 'Compliance', score: 80, fullMark: 100 },
      { metric: 'Vulnerabilities', score: 100, fullMark: 100 },
    ]);
  });

  it('derives authentication and authorization from reported events', () => {
    const posture = deriveSecurityPosture(metrics, [
      event({ id: '1', type: 'auth', result: 'success' }),
      event({ id: '2', type: 'auth', result: 'failure' }),
      event({ id: '3', type: 'access', result: 'success' }),
      event({ id: '4', type: 'access', result: 'failure' }),
      event({ id: '5', type: 'access', result: 'blocked' }),
    ]);

    expect(posture).toEqual(
      expect.arrayContaining([
        { metric: 'Authentication', score: 50, fullMark: 100 },
        { metric: 'Authorization', score: 33, fullMark: 100 },
      ]),
    );
    expect(posture.map((axis) => axis.metric)).not.toContain('Monitoring');
    expect(posture.map((axis) => axis.metric)).not.toContain('Incident Response');
  });

  it('derives a vulnerability axis from live finding counts', () => {
    const posture = deriveSecurityPosture(
      { ...metrics, vulnerabilityCount: { critical: 1, high: 2, medium: 0, low: 0, info: 0 } },
      [],
    );
    expect(posture).toEqual(
      expect.arrayContaining([{ metric: 'Vulnerabilities', score: 55, fullMark: 100 }]),
    );
  });

  it('returns no axes when there is no metrics payload', () => {
    expect(deriveSecurityPosture(null, [])).toEqual([]);
  });
});

describe('normalizeStreamEvent', () => {
  it('maps the server stream shape onto a SecurityEvent', () => {
    expect(
      normalizeStreamEvent({
        id: 'ws-1',
        type: 'scan.completed',
        severity: 'high',
        message: 'Scan completed with 2 high findings',
        source: 'security_scan',
        timestamp: '2026-12-04T11:00:00Z',
      }),
    ).toEqual({
      id: 'ws-1',
      timestamp: '2026-12-04T11:00:00Z',
      type: 'threat',
      severity: 'high',
      source: 'security_scan',
      action: 'scan.completed',
      result: 'success',
      details: 'Scan completed with 2 high findings',
    });
  });

  it('rejects a payload without an id', () => {
    expect(normalizeStreamEvent({ type: 'auth' })).toBeNull();
    expect(normalizeStreamEvent(null)).toBeNull();
  });
});
