import {
  durationToSeconds,
  orchestrationApi,
  secondsToDuration,
  type AutoScalerTarget,
  type HealingTarget,
  type OrchestrationPolicy,
} from '@/lib/api/orchestration';

jest.mock('@/lib/auth', () => ({
  authService: { getToken: jest.fn(() => 'test-token') },
}));

type Call = { url: string; method: string; body: unknown; headers: Record<string, string> };

function jsonResponse(payload: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => payload,
    text: async () => JSON.stringify(payload),
  } as Response;
}

function emptyResponse(status: number): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => {
      throw new Error('no body');
    },
    text: async () => '',
  } as unknown as Response;
}

function installFetch(responder: (call: Call) => Response): Call[] {
  const calls: Call[] = [];
  global.fetch = jest.fn(async (input: string, init: RequestInit = {}) => {
    const call: Call = {
      url: String(input),
      method: (init.method || 'GET').toUpperCase(),
      body: init.body ? JSON.parse(String(init.body)) : null,
      headers: (init.headers || {}) as Record<string, string>,
    };
    calls.push(call);
    return responder(call);
  }) as unknown as typeof fetch;
  return calls;
}

function pathOf(url: string): string {
  return new URL(url).pathname + new URL(url).search;
}

const thresholds = {
  cpu_scale_up_threshold: 0.8,
  cpu_scale_down_threshold: 0.2,
  memory_scale_up_threshold: 0.85,
  memory_scale_down_threshold: 0.3,
  min_replicas: 1,
  max_replicas: 4,
  cooldown_period: 300_000_000_000,
  scale_up_stabilization: 0,
  scale_down_stabilization: 0,
  prediction_weight: 0.5,
};

const target: AutoScalerTarget = {
  id: 'vm 1',
  type: 'vm',
  enabled: true,
  thresholds,
  created_at: '2026-12-01T00:00:00Z',
  updated_at: '2026-12-01T00:00:00Z',
};

const healingTarget: HealingTarget = {
  id: 'vm-1',
  type: 'vm',
  name: 'Web',
  enabled: true,
  health_check_config: {
    interval: 30_000_000_000,
    timeout: 10_000_000_000,
    healthy_threshold: 3,
    unhealthy_threshold: 2,
    failure_threshold: 5,
    check_type: 'metrics',
    enable_proactive_checks: true,
  },
  recovery_config: {
    enable_auto_recovery: true,
    max_recovery_attempts: 3,
    recovery_timeout: 600_000_000_000,
    backoff_strategy: 'exponential',
  },
  created_at: '2026-12-01T00:00:00Z',
  updated_at: '2026-12-01T00:00:00Z',
};

const policy: OrchestrationPolicy = {
  id: 'p-1',
  name: 'Spread',
  description: '',
  version: '1.0.0',
  namespace: 'default',
  enabled: true,
  priority: 5,
  selector: null,
  rules: [],
  created_at: '2026-12-01T00:00:00Z',
  updated_at: '2026-12-01T00:00:00Z',
  created_by: 'admin',
};

describe('orchestrationApi', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('converts durations between Go nanoseconds and UI seconds', () => {
    expect(secondsToDuration(30)).toBe(30_000_000_000);
    expect(durationToSeconds(30_000_000_000)).toBe(30);
    expect(secondsToDuration(-1)).toBe(0);
    expect(durationToSeconds(Number.NaN)).toBe(0);
  });

  it('sends the bearer token on every request', async () => {
    const calls = installFetch(() => jsonResponse({ state: 'running' }));

    await orchestrationApi.getStatus();

    expect(calls[0].url).toContain('/api/orchestration/status');
    expect(calls[0].method).toBe('GET');
    expect(calls[0].headers.Authorization).toBe('Bearer test-token');
  });

  it('maps every autoscaling route', async () => {
    const calls = installFetch((call) => {
      if (call.method === 'DELETE') {
        return emptyResponse(204);
      }
      if (pathOf(call.url) === '/api/orchestration/autoscaling/targets') {
        return jsonResponse({ targets: [target], count: 1 });
      }
      if (pathOf(call.url).includes('/decision')) {
        return jsonResponse({ target_id: 'vm 1', action: 'no_action' });
      }
      if (pathOf(call.url).includes('/prediction')) {
        return jsonResponse({ target_id: 'vm 1', horizon_minutes: 45 });
      }
      if (pathOf(call.url).endsWith('/autoscaling/status')) {
        return jsonResponse({ running: true });
      }
      return jsonResponse(target);
    });

    await orchestrationApi.autoscaling.getStatus();
    const list = await orchestrationApi.autoscaling.listTargets();
    await orchestrationApi.autoscaling.createTarget(target);
    await orchestrationApi.autoscaling.getTarget(target.id);
    await orchestrationApi.autoscaling.updateTarget(target.id, target);
    await orchestrationApi.autoscaling.deleteTarget(target.id);
    await orchestrationApi.autoscaling.getDecision(target.id);
    await orchestrationApi.autoscaling.getPrediction(target.id, 45);

    expect(list.targets).toHaveLength(1);
    expect(calls.map((call) => `${call.method} ${pathOf(call.url)}`)).toEqual([
      'GET /api/orchestration/autoscaling/status',
      'GET /api/orchestration/autoscaling/targets',
      'POST /api/orchestration/autoscaling/targets',
      'GET /api/orchestration/autoscaling/targets/vm%201',
      'PUT /api/orchestration/autoscaling/targets/vm%201',
      'DELETE /api/orchestration/autoscaling/targets/vm%201',
      'GET /api/orchestration/autoscaling/targets/vm%201/decision',
      'GET /api/orchestration/autoscaling/targets/vm%201/prediction?horizon=45',
    ]);
    expect(calls[2].body).toEqual({
      id: 'vm 1',
      type: 'vm',
      enabled: true,
      thresholds,
    });
  });

  it('maps every healing route', async () => {
    const calls = installFetch((call) => {
      if (call.method === 'DELETE') {
        return emptyResponse(204);
      }
      if (pathOf(call.url).includes('/history')) {
        return jsonResponse({ history: [], count: 0 });
      }
      if (pathOf(call.url).includes('/health')) {
        return jsonResponse({ target_id: 'vm-1', healthy: true });
      }
      if (pathOf(call.url).includes('/heal')) {
        return jsonResponse({ id: 'h-1', status: 'successful' });
      }
      if (pathOf(call.url).endsWith('/healing/status')) {
        return jsonResponse({ running: true });
      }
      if (pathOf(call.url).endsWith('/healing/targets')) {
        return call.method === 'GET'
          ? jsonResponse({ targets: [healingTarget], count: 1 })
          : jsonResponse(healingTarget);
      }
      return jsonResponse(healingTarget);
    });

    await orchestrationApi.healing.getStatus();
    await orchestrationApi.healing.listTargets();
    await orchestrationApi.healing.createTarget(healingTarget);
    await orchestrationApi.healing.getTarget('vm-1');
    await orchestrationApi.healing.updateTarget('vm-1', healingTarget);
    await orchestrationApi.healing.deleteTarget('vm-1');
    await orchestrationApi.healing.heal('vm-1', 'disk stall');
    await orchestrationApi.healing.getHealth('vm-1');
    await orchestrationApi.healing.getHistory('vm-1', 5);

    expect(calls.map((call) => `${call.method} ${pathOf(call.url)}`)).toEqual([
      'GET /api/orchestration/healing/status',
      'GET /api/orchestration/healing/targets',
      'POST /api/orchestration/healing/targets',
      'GET /api/orchestration/healing/targets/vm-1',
      'PUT /api/orchestration/healing/targets/vm-1',
      'DELETE /api/orchestration/healing/targets/vm-1',
      'POST /api/orchestration/healing/targets/vm-1/heal',
      'GET /api/orchestration/healing/targets/vm-1/health',
      'GET /api/orchestration/healing/targets/vm-1/history?limit=5',
    ]);
    expect(calls[6].body).toEqual({ reason: 'disk stall' });
  });

  it('maps placement create and lookup', async () => {
    const calls = installFetch(() => jsonResponse({ request_id: 'placement-1' }));

    await orchestrationApi.placement.create({
      vm_id: 'vm-9',
      vm_spec: { cpu_cores: 2, memory_mb: 2048, storage_gb: 20 },
      strategy: 'balanced',
      exclude_nodes: ['fab-b'],
    });
    await orchestrationApi.placement.get('placement-1');

    expect(calls.map((call) => `${call.method} ${pathOf(call.url)}`)).toEqual([
      'POST /api/orchestration/placement',
      'GET /api/orchestration/placement/placement-1',
    ]);
    expect(calls[0].body).toEqual({
      vm_id: 'vm-9',
      vm_spec: { cpu_cores: 2, memory_mb: 2048, storage_gb: 20 },
      strategy: 'balanced',
      exclude_nodes: ['fab-b'],
    });
  });

  it('maps every policy route, including the filter query', async () => {
    const calls = installFetch((call) => {
      if (call.method === 'DELETE') {
        return emptyResponse(204);
      }
      if (pathOf(call.url).includes('/evaluate-all')) {
        return jsonResponse({ results: [], count: 0 });
      }
      if (pathOf(call.url).includes('/validate')) {
        return jsonResponse({ valid: true });
      }
      if (pathOf(call.url).endsWith('/policies?namespace=prod&enabled=true&limit=5&offset=10')) {
        return jsonResponse({ policies: [policy], count: 1 });
      }
      if (pathOf(call.url) === '/api/orchestration/policies') {
        return jsonResponse(policy, 201);
      }
      return jsonResponse(policy);
    });

    const context = { resource_type: 'vm', resource_id: 'vm-1' };

    await orchestrationApi.policies.list({
      namespace: 'prod',
      enabled: true,
      limit: 5,
      offset: 10,
    });
    await orchestrationApi.policies.create(policy);
    await orchestrationApi.policies.get('p-1');
    await orchestrationApi.policies.update('p-1', policy);
    await orchestrationApi.policies.remove('p-1');
    await orchestrationApi.policies.evaluate('p-1', context);
    await orchestrationApi.policies.evaluateAll(context);
    await orchestrationApi.policies.validate('new', policy);

    expect(calls.map((call) => `${call.method} ${pathOf(call.url)}`)).toEqual([
      'GET /api/orchestration/policies?namespace=prod&enabled=true&limit=5&offset=10',
      'POST /api/orchestration/policies',
      'GET /api/orchestration/policies/p-1',
      'PUT /api/orchestration/policies/p-1',
      'DELETE /api/orchestration/policies/p-1',
      'POST /api/orchestration/policies/p-1/evaluate',
      'POST /api/orchestration/policies/evaluate-all',
      'POST /api/orchestration/policies/new/validate',
    ]);
    expect(calls[5].body).toEqual(context);
    expect(calls[6].body).toEqual(context);
    // Timestamps are the server's: never sent.
    const { created_at: _created, updated_at: _updated, ...sent } = policy;
    expect(calls[1].body).toEqual(sent);
    expect(calls[7].body).toEqual(sent);
  });

  it('sends a new policy without the empty timestamps the server rejects', async () => {
    const calls = installFetch(() => jsonResponse({ valid: true }));

    await orchestrationApi.policies.validate('new', { ...policy, id: '', created_at: '', updated_at: '' });

    expect(calls[0].body).not.toHaveProperty('created_at');
    expect(calls[0].body).not.toHaveProperty('updated_at');
  });

  it('surfaces the server error message and details', async () => {
    installFetch(() =>
      jsonResponse({ error: 'Failed to get scaling decision', details: 'target not found' }, 500),
    );

    await expect(orchestrationApi.autoscaling.getDecision('missing')).rejects.toThrow(
      'Failed to get scaling decision: target not found',
    );
  });

  it('surfaces an unknown placement id', async () => {
    installFetch(() => jsonResponse({ error: 'Placement decision not found' }, 404));

    await expect(orchestrationApi.placement.get('placement-1')).rejects.toThrow('Placement decision not found');
  });

  it('resolves DELETE with no body', async () => {
    installFetch(() => emptyResponse(204));

    await expect(orchestrationApi.policies.remove('p-1')).resolves.toBeUndefined();
  });
});
