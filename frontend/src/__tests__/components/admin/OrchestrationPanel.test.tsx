import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe, toHaveNoViolations } from 'jest-axe';
import type * as ReactModule from 'react';
import type { ReactElement, ReactNode } from 'react';

import OrchestrationPanel from '@/components/admin/OrchestrationPanel';

expect.extend(toHaveNoViolations);

// The role is mutable so one test can render the panel as a viewer; the
// factory reads it lazily, when the component asks for the current user.
let mockRole = 'admin';

jest.mock('@/lib/auth', () => ({
  authService: {
    getToken: () => 'test-token',
    getCurrentUser: () => ({ role: mockRole, roles: [mockRole] }),
  },
}));

jest.mock('@/components/ui/dialog', () => ({
  Dialog: ({ open, children }: { open?: boolean; children: ReactNode }) => (open ? <>{children}</> : null),
  DialogContent: ({ children }: { children: ReactNode }) => (
    <div role="dialog" aria-labelledby="mock-dialog-title">
      {children}
    </div>
  ),
  DialogHeader: ({ children }: { children: ReactNode }) => <>{children}</>,
  DialogFooter: ({ children }: { children: ReactNode }) => <>{children}</>,
  DialogTitle: ({ children }: { children: ReactNode }) => <h2 id="mock-dialog-title">{children}</h2>,
  DialogDescription: ({ children }: { children: ReactNode }) => <p>{children}</p>,
}));

// Radix Select cannot be opened in jsdom; render it as a native select with
// the trigger's accessible name and the items as options.
jest.mock('@/components/ui/select', () => {
  const { Children, isValidElement } = jest.requireActual<typeof ReactModule>('react');
  function SelectTrigger(_props: { 'aria-label'?: string; children?: ReactNode }) {
    return null;
  }
  function SelectValue() {
    return null;
  }
  function SelectContent({ children }: { children: ReactNode }) {
    return <>{children}</>;
  }
  function SelectItem({ value, children }: { value: string; children: ReactNode }) {
    return <option value={value}>{children}</option>;
  }
  function Select({
    value,
    onValueChange,
    disabled,
    children,
  }: {
    value?: string;
    onValueChange?: (value: string) => void;
    disabled?: boolean;
    children: ReactNode;
  }) {
    let label: string | undefined;
    const options: ReactNode[] = [];
    Children.forEach(children, (child) => {
      if (!isValidElement(child)) return;
      const element = child as ReactElement<{ 'aria-label'?: string; children?: ReactNode }>;
      if (element.type === SelectTrigger) label = element.props['aria-label'];
      if (element.type === SelectContent) options.push(element.props.children);
    });
    return (
      <select
        aria-label={label}
        value={value}
        disabled={disabled}
        onChange={(event) => onValueChange?.(event.target.value)}
      >
        {options}
      </select>
    );
  }
  return { Select, SelectTrigger, SelectValue, SelectContent, SelectItem };
});

function jsonResponse(payload: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => payload,
    text: async () => JSON.stringify(payload),
  } as Response;
}

type Call = { url: string; method: string; body: unknown };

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

const autoscalingTarget = {
  id: 'vm-1',
  type: 'vm',
  enabled: true,
  thresholds,
  created_at: '2026-12-01T00:00:00Z',
  updated_at: '2026-12-01T00:00:00Z',
};

const healingTarget = {
  id: 'vm-1',
  type: 'vm',
  name: 'Web frontend',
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

const placementDecision = {
  request_id: 'placement-1',
  vm_id: 'vm-9',
  selected_node: 'node-1',
  score: 0.9,
  confidence: 0.8,
  explanation: 'best fit for the request',
  alternatives: [],
  timestamp: '2026-12-09T12:00:00Z',
};

const policy = {
  id: 'p-1',
  name: 'Spread across nodes',
  description: 'Keep neighbours apart',
  version: '1.0.0',
  namespace: 'default',
  enabled: true,
  priority: 10,
  selector: null,
  rules: [],
  created_at: '2026-12-01T00:00:00Z',
  updated_at: '2026-12-01T00:00:00Z',
  created_by: 'admin',
};

function installFetch(): Call[] {
  const calls: Call[] = [];
  global.fetch = jest.fn(async (input: string, init: RequestInit = {}) => {
    const url = new URL(String(input));
    const method = (init.method || 'GET').toUpperCase();
    const body = init.body ? JSON.parse(String(init.body)) : null;
    calls.push({ url: url.pathname + url.search, method, body });

    if (url.pathname === '/api/orchestration/status') {
      return jsonResponse({
        state: 'running',
        start_time: '2026-12-01T00:00:00Z',
        active_policies: 2,
        events_processed: 17,
        metrics: { scaling_recommendations_total: 1 },
      });
    }
    if (url.pathname === '/api/orchestration/autoscaling/status') {
      return jsonResponse({
        running: true,
        targets_count: 1,
        decisions_count: 3,
        predictions_count: 2,
        last_decision_time: '2026-12-09T10:00:00Z',
        model_info: {
          model_type: 'linear_trend',
          version: '1.0.0',
          trained_at: '2026-12-01T00:00:00Z',
          data_points: 120,
          accuracy: 0.82,
        },
        uptime: 7_200_000_000_000,
      });
    }
    if (url.pathname === '/api/orchestration/healing/status') {
      return jsonResponse({
        running: true,
        targets_count: 1,
        active_healings: 0,
        healing_attempts: 4,
        successful_healing: 3,
        failed_healing: 1,
        // Percent, as the healing controller reports it (0 to 100).
        success_rate: 75,
        monitoring_interval: 30_000_000_000,
      });
    }
    if (url.pathname === '/api/orchestration/autoscaling/targets') {
      if (method === 'POST') {
        return jsonResponse(body, 201);
      }
      return jsonResponse({ targets: [autoscalingTarget], count: 1 });
    }
    if (url.pathname === '/api/orchestration/autoscaling/targets/vm-1/decision') {
      // No current_scale/target_scale: the server counts no replicas.
      return jsonResponse({
        recommendation_only: true,
        target_id: 'vm-1',
        decision_time: '2026-12-09T10:00:00Z',
        action: 'scale_up',
        reason: 'CPU usage 91.00% exceeds threshold 80.00%',
        confidence: 0.5,
      });
    }
    if (url.pathname.startsWith('/api/orchestration/autoscaling/targets/')) {
      return jsonResponse(method === 'PUT' ? body : autoscalingTarget);
    }
    if (url.pathname === '/api/orchestration/healing/targets') {
      return jsonResponse({ targets: [healingTarget], count: 1 });
    }
    if (url.pathname === '/api/orchestration/healing/targets/vm-1/heal') {
      return jsonResponse({
        id: 'heal-1',
        target_id: 'vm-1',
        decision_time: '2026-12-09T11:00:00Z',
        strategy: 'restart',
        actions: [],
        estimated_time: 0,
        confidence: 0.9,
        reason: 'disk stall',
        status: 'successful',
      });
    }
    if (url.pathname === '/api/orchestration/healing/targets/vm-1/history') {
      return jsonResponse({ history: [], count: 0 });
    }
    if (url.pathname === '/api/orchestration/healing/targets/vm-1/health') {
      return jsonResponse({
        target_id: 'vm-1',
        healthy: true,
        health_score: 1,
        last_check_time: '2026-12-09T11:00:00Z',
        consecutive_failures: 0,
        consecutive_success: 4,
        uptime_percentage: 99.5,
        healthy_checks: 199,
        total_checks: 200,
      });
    }
    if (url.pathname === '/api/orchestration/policies') {
      if (method === 'POST') {
        return jsonResponse({ ...body, id: 'p-2' }, 201);
      }
      return jsonResponse({ policies: [policy], count: 1 });
    }
    if (url.pathname === '/api/orchestration/policies/p-1') {
      return jsonResponse(method === 'PUT' ? body : policy);
    }
    if (url.pathname === '/api/orchestration/policies/new/validate') {
      if (body.name === 'Broken policy') {
        return jsonResponse({
          valid: false,
          errors: [{ field: 'rules[0].name', code: 'required', message: 'Rule name is required' }],
          warnings: [],
        });
      }
      return jsonResponse({ valid: true, errors: [], warnings: [] });
    }
    if (url.pathname === '/api/orchestration/placement') {
      return jsonResponse(placementDecision);
    }
    if (url.pathname === '/api/orchestration/placement/placement-1') {
      return jsonResponse(placementDecision);
    }
    if (url.pathname.startsWith('/api/orchestration/placement/')) {
      return jsonResponse({ error: 'Placement decision not found', status: 404 }, 404);
    }

    return jsonResponse({ error: `unhandled ${method} ${url.pathname}` }, 500);
  }) as unknown as typeof fetch;
  return calls;
}

async function openTab(name: string) {
  await userEvent.click(await screen.findByRole('tab', { name }));
}

describe('OrchestrationPanel', () => {
  let calls: Call[];

  beforeEach(() => {
    mockRole = 'admin';
    calls = installFetch();
  });

  it('renders the engine overview with live status data', async () => {
    const { container } = render(<OrchestrationPanel />);

    expect(await screen.findByText('Events processed')).toBeInTheDocument();
    expect(screen.getByText('17')).toBeInTheDocument();
    expect(screen.getByText('Active policies')).toBeInTheDocument();
    expect(screen.getByText('75.0%')).toBeInTheDocument();
    expect(screen.getAllByText('running').length).toBeGreaterThan(0);

    expect(await axe(container)).toHaveNoViolations();
  });

  it('lists autoscaling targets and creates a new one', async () => {
    render(<OrchestrationPanel />);
    await openTab('Autoscaling');

    expect(await screen.findByText('vm-1')).toBeInTheDocument();
    expect(screen.getByText('80% / 20%')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: /new target/i }));
    await userEvent.type(screen.getByLabelText('Target id'), 'vm-2');
    await userEvent.click(screen.getByRole('button', { name: 'Create target' }));

    await waitFor(() => {
      expect(calls.some((call) => call.method === 'POST' && call.url === '/api/orchestration/autoscaling/targets')).toBe(true);
    });
    const createCall = calls.find(
      (call) => call.method === 'POST' && call.url === '/api/orchestration/autoscaling/targets',
    );
    expect(createCall?.body).toMatchObject({
      id: 'vm-2',
      type: 'vm',
      enabled: true,
      thresholds: {
        cpu_scale_up_threshold: 0.8,
        cpu_scale_down_threshold: 0.2,
        memory_scale_up_threshold: 0.85,
        memory_scale_down_threshold: 0.3,
      },
    });
  });

  it('edits an autoscaling target from its fresh single-target read', async () => {
    render(<OrchestrationPanel />);
    await openTab('Autoscaling');
    await screen.findByText('vm-1');

    await userEvent.click(screen.getByRole('button', { name: 'Edit autoscaling target vm-1' }));
    await waitFor(() => expect(screen.getByLabelText('Target id')).toHaveValue('vm-1'));

    const cpuUp = screen.getByLabelText('CPU scale-up threshold');
    await userEvent.clear(cpuUp);
    await userEvent.type(cpuUp, '0.9');
    await userEvent.click(screen.getByRole('button', { name: 'Save target' }));

    await waitFor(() => {
      expect(calls.some((call) => call.method === 'PUT' && call.url === '/api/orchestration/autoscaling/targets/vm-1')).toBe(true);
    });
    const updateCall = calls.find(
      (call) => call.method === 'PUT' && call.url === '/api/orchestration/autoscaling/targets/vm-1',
    );
    expect(updateCall?.body).toMatchObject({
      id: 'vm-1',
      thresholds: { cpu_scale_up_threshold: 0.9 },
    });
  });

  it('shows a recommendation without replica counts as a direction only', async () => {
    render(<OrchestrationPanel />);
    await openTab('Autoscaling');
    await screen.findByText('vm-1');

    await userEvent.click(screen.getByRole('button', { name: 'View scaling decision for vm-1' }));

    expect(await screen.findByText('scale_up')).toBeInTheDocument();
    expect(screen.getByText('direction only: the replica count is not measured')).toBeInTheDocument();
    expect(screen.queryByText(/recommended replicas/)).not.toBeInTheDocument();
  });

  it('heals a target after a confirmation with a reason', async () => {
    render(<OrchestrationPanel />);
    await openTab('Healing');
    await screen.findByText('Web frontend');

    await userEvent.click(screen.getByRole('button', { name: 'Heal target vm-1' }));
    await userEvent.type(screen.getByLabelText('Reason'), 'disk stall');
    await userEvent.click(screen.getByRole('button', { name: 'Trigger healing' }));

    await waitFor(() => {
      expect(calls.some((call) => call.method === 'POST' && call.url === '/api/orchestration/healing/targets/vm-1/heal')).toBe(true);
    });
    const healCall = calls.find(
      (call) => call.method === 'POST' && call.url === '/api/orchestration/healing/targets/vm-1/heal',
    );
    expect(healCall?.body).toEqual({ reason: 'disk stall' });
    expect(await screen.findByText(/Healing decision successful/)).toBeInTheDocument();
  });

  it('submits a placement request and shows the decision', async () => {
    render(<OrchestrationPanel />);
    await openTab('Placement');

    await userEvent.type(await screen.findByLabelText('VM id'), 'vm-9');
    await userEvent.click(screen.getByRole('button', { name: 'Request placement' }));

    expect(await screen.findByText('Decision placement-1')).toBeInTheDocument();
    expect(screen.getByText('node-1')).toBeInTheDocument();

    const placementCall = calls.find((call) => call.url === '/api/orchestration/placement');
    expect(placementCall?.body).toMatchObject({
      vm_id: 'vm-9',
      vm_spec: { cpu_cores: 2, memory_mb: 2048, storage_gb: 20 },
      strategy: 'balanced',
    });

    // The new decision's id is ready to be looked up.
    expect(screen.getByLabelText('Request id')).toHaveValue('placement-1');
    await userEvent.click(screen.getByRole('button', { name: 'Look up' }));
    expect(await screen.findByText('Stored decision placement-1 for VM vm-9')).toBeInTheDocument();
    expect(calls.some((call) => call.method === 'GET' && call.url === '/api/orchestration/placement/placement-1')).toBe(true);
  });

  it('reports a placement id the server does not know', async () => {
    render(<OrchestrationPanel />);
    await openTab('Placement');

    await userEvent.type(await screen.findByLabelText('Request id'), 'placement-404');
    await userEvent.click(screen.getByRole('button', { name: 'Look up' }));

    expect(await screen.findByRole('alert')).toHaveTextContent('Placement decision not found');
    expect(screen.queryByText(/Stored decision/)).not.toBeInTheDocument();
  });

  it('lists the errors of an invalid policy', async () => {
    render(<OrchestrationPanel />);
    await openTab('Policies');
    await screen.findByText('Spread across nodes');

    await userEvent.click(screen.getByRole('button', { name: /new policy/i }));
    await userEvent.type(screen.getByLabelText('Name'), 'Broken policy');
    await userEvent.click(screen.getByRole('button', { name: 'Validate' }));

    expect(await screen.findByText('Policy is invalid')).toBeInTheDocument();
    expect(screen.getByText('rules[0].name: Rule name is required')).toBeInTheDocument();
  });

  it('creates a policy and validates the draft body', async () => {
    render(<OrchestrationPanel />);
    await openTab('Policies');
    await screen.findByText('Spread across nodes');

    await userEvent.click(screen.getByRole('button', { name: /new policy/i }));
    await userEvent.type(screen.getByLabelText('Name'), 'Placement preference');

    await userEvent.click(screen.getByRole('button', { name: 'Validate' }));
    expect(await screen.findByText('Policy is valid')).toBeInTheDocument();
    const validateCall = calls.find((call) => call.url === '/api/orchestration/policies/new/validate');
    expect(validateCall?.body).toMatchObject({ name: 'Placement preference' });

    await userEvent.click(screen.getByRole('button', { name: 'Create policy' }));
    await waitFor(() => {
      expect(calls.some((call) => call.method === 'POST' && call.url === '/api/orchestration/policies')).toBe(true);
    });
    const createCall = calls.find(
      (call) => call.method === 'POST' && call.url === '/api/orchestration/policies',
    );
    expect(createCall?.body).toMatchObject({ name: 'Placement preference', enabled: true });
  });

  it('edits an existing policy after loading it by id', async () => {
    render(<OrchestrationPanel />);
    await openTab('Policies');
    await screen.findByText('Spread across nodes');

    await userEvent.click(screen.getByRole('button', { name: 'Edit policy Spread across nodes' }));
    await waitFor(() => expect(screen.getByLabelText('Name')).toHaveValue('Spread across nodes'));

    const priority = screen.getByLabelText('Priority');
    await userEvent.clear(priority);
    await userEvent.type(priority, '20');
    await userEvent.click(screen.getByRole('button', { name: 'Save policy' }));

    await waitFor(() => {
      expect(calls.some((call) => call.method === 'PUT' && call.url === '/api/orchestration/policies/p-1')).toBe(true);
    });
    const updateCall = calls.find(
      (call) => call.method === 'PUT' && call.url === '/api/orchestration/policies/p-1',
    );
    expect(updateCall?.body).toMatchObject({ id: 'p-1', priority: 20 });
  });

  it('explains the admin restriction instead of rendering the panel', async () => {
    mockRole = 'viewer';

    render(<OrchestrationPanel />);

    expect(await screen.findByText('Admin access required')).toBeInTheDocument();
    expect(screen.queryByRole('tab', { name: 'Policies' })).not.toBeInTheDocument();
  });
});
