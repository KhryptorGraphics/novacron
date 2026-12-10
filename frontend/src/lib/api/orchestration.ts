import { buildApiUrl } from '@/lib/api/origin';
import { authService } from '@/lib/auth';

// Mirrors backend/api/orchestration/handlers.go and the types it encodes.
// Every route lives under /api/orchestration and is admin-only on the server;
// the panel's role checks only decide what is shown.
//
// Durations in these payloads are Go time.Duration values, which encode as
// integer nanoseconds. The UI collects seconds; these helpers convert.

export type EngineState = 'starting' | 'running' | 'stopping' | 'stopped' | 'error';

export type EngineStatus = {
  state: EngineState | string;
  start_time: string;
  active_policies: number;
  events_processed: number;
  metrics: Record<string, unknown>;
};

export type ScalingThresholds = {
  cpu_scale_up_threshold: number;
  cpu_scale_down_threshold: number;
  memory_scale_up_threshold: number;
  memory_scale_down_threshold: number;
  min_replicas: number;
  max_replicas: number;
  /** nanoseconds */
  cooldown_period: number;
  /** nanoseconds */
  scale_up_stabilization: number;
  /** nanoseconds */
  scale_down_stabilization: number;
  prediction_weight: number;
};

export type AutoScalerTargetType = 'vm' | 'node' | 'cluster';

export type AutoScalerTarget = {
  id: string;
  type: AutoScalerTargetType | string;
  enabled: boolean;
  thresholds: ScalingThresholds | null;
  metadata?: Record<string, unknown>;
  created_at: string;
  updated_at: string;
};

export type ModelInfo = {
  model_type: string;
  version: string;
  trained_at: string;
  data_points: number;
  accuracy: number;
  parameters?: Record<string, unknown>;
};

export type AutoScalerStatus = {
  running: boolean;
  targets_count: number;
  decisions_count: number;
  predictions_count: number;
  last_decision_time: string;
  model_info: ModelInfo;
  /** nanoseconds */
  uptime: number;
};

export type ScalingAction = 'scale_up' | 'scale_down' | 'no_action';

export type ScalingDecision = {
  target_id: string;
  decision_time: string;
  action: ScalingAction | string;
  current_scale: number;
  target_scale: number;
  reason: string;
  confidence: number;
  cooldown_until?: string;
  metadata?: Record<string, unknown>;
};

export type TrendDirection = 'increasing' | 'decreasing' | 'stable' | 'volatile';

export type ResourcePrediction = {
  target_id: string;
  prediction_time: string;
  horizon_minutes: number;
  predicted_cpu: number;
  predicted_memory: number;
  predicted_load: number;
  confidence: number;
  trend_direction: TrendDirection | string;
  seasonal_factor: number;
  anomaly_score: number;
  metadata?: Record<string, unknown>;
};

export type HealingTargetType = 'vm' | 'node' | 'service' | 'cluster';
export type HealthCheckType = 'http' | 'tcp' | 'ping' | 'custom' | 'metrics';
export type BackoffStrategy = 'fixed' | 'exponential' | 'linear';

export type HealthCheckConfig = {
  /** nanoseconds */
  interval: number;
  /** nanoseconds */
  timeout: number;
  healthy_threshold: number;
  unhealthy_threshold: number;
  failure_threshold: number;
  check_type: HealthCheckType | string;
  check_parameters?: Record<string, unknown>;
  enable_proactive_checks: boolean;
};

export type RecoveryConfig = {
  enable_auto_recovery: boolean;
  max_recovery_attempts: number;
  /** nanoseconds */
  recovery_timeout: number;
  backoff_strategy: BackoffStrategy | string;
  preferred_strategies?: string[];
  fallback_strategies?: string[];
};

export type HealingTarget = {
  id: string;
  type: HealingTargetType | string;
  name: string;
  enabled: boolean;
  health_check_config: HealthCheckConfig | null;
  recovery_config: RecoveryConfig | null;
  metadata?: Record<string, unknown>;
  created_at: string;
  updated_at: string;
};

export type HealingControllerStatus = {
  running: boolean;
  targets_count: number;
  active_healings: number;
  healing_attempts: number;
  successful_healing: number;
  failed_healing: number;
  success_rate: number;
  /** nanoseconds */
  monitoring_interval: number;
};

export type FailureInfo = {
  target_id: string;
  failure_type: string;
  severity: string;
  description: string;
  detected_at: string;
  last_occurrence: string;
  occurrence_count: number;
  symptoms?: string[];
};

export type HealingAction = {
  type: string;
  target: string;
  parameters?: Record<string, unknown>;
};

export type HealingDecision = {
  id: string;
  target_id: string;
  decision_time: string;
  failure_info?: FailureInfo | null;
  strategy: string;
  actions: HealingAction[];
  /** nanoseconds */
  estimated_time: number;
  confidence: number;
  reason: string;
  status: string;
  result?: Record<string, unknown> | null;
  metadata?: Record<string, unknown>;
};

export type RecoveryStatus = {
  in_progress: boolean;
  current_strategy?: string;
  attempts: number;
  max_attempts: number;
  last_attempt_time?: string;
  last_attempt_result?: string;
};

export type HealthStatus = {
  target_id: string;
  healthy: boolean;
  health_score: number;
  last_check_time: string;
  consecutive_failures: number;
  consecutive_success: number;
  uptime_percentage: number;
  failure_reason?: string;
  recovery_status?: RecoveryStatus | null;
};

export type PlacementStrategy =
  | 'balanced'
  | 'consolidated'
  | 'performance'
  | 'efficiency'
  | 'cost_optimized';

export type VMSpec = {
  cpu_cores: number;
  memory_mb: number;
  storage_gb: number;
  labels?: Record<string, string>;
};

export type PlacementRequest = {
  vm_id: string;
  vm_spec: VMSpec;
  constraints?: Record<string, unknown>[];
  preferences?: Record<string, unknown>[];
  strategy?: PlacementStrategy | string;
  exclude_nodes?: string[];
};

export type PlacementAlternative = {
  node_id: string;
  score: number;
  explanation: string;
};

export type PlacementDecision = {
  request_id: string;
  vm_id: string;
  selected_node: string;
  score: number;
  confidence: number;
  explanation: string;
  alternatives: PlacementAlternative[];
  timestamp: string;
  metadata?: Record<string, unknown>;
};

export type ResourceType = 'vm' | 'node' | 'service' | 'cluster' | '*';

export type PolicySelector = {
  match_labels?: Record<string, string>;
  match_tags?: Record<string, string>;
  resource_types?: (ResourceType | string)[];
  namespaces?: string[];
  cel_expression?: string;
  match_any?: boolean;
};

export type PolicyRule = {
  id: string;
  name: string;
  type: string;
  priority: number;
  enabled: boolean;
  conditions?: Record<string, unknown>[];
  actions: Record<string, unknown>[];
  parameters?: Record<string, unknown>;
  dsl?: string;
};

export type OrchestrationPolicy = {
  id: string;
  name: string;
  description: string;
  version: string;
  namespace: string;
  enabled: boolean;
  priority: number;
  selector: PolicySelector | null;
  rules: PolicyRule[];
  dsl?: string;
  created_at: string;
  updated_at: string;
  created_by: string;
  tags?: string[];
  metadata?: Record<string, unknown>;
};

export type PolicyEvaluationContext = {
  request_id?: string;
  timestamp?: string;
  resource_type?: ResourceType | string;
  resource_id?: string;
  labels?: Record<string, string>;
  tags?: Record<string, string>;
  metrics?: Record<string, number>;
  attributes?: Record<string, unknown>;
  event_type?: string;
  event_data?: Record<string, unknown>;
  namespace?: string;
  user?: string;
  request_source?: string;
};

export type RuleEvaluationResult = {
  rule_id: string;
  rule_name: string;
  rule_type: string;
  matched: boolean;
  score: number;
  explanation: string;
};

export type PolicyEvaluationResult = {
  policy_id: string;
  policy_name: string;
  matched: boolean;
  score: number;
  confidence: number;
  rule_results: RuleEvaluationResult[];
  explanation: string;
  evaluated_at: string;
  /** nanoseconds */
  duration: number;
  metadata?: Record<string, unknown>;
};

export type ValidationIssue = {
  field: string;
  code: string;
  message: string;
  line?: number;
  column?: number;
};

export type PolicyValidationResult = {
  valid: boolean;
  errors?: ValidationIssue[];
  warnings?: ValidationIssue[];
  metadata?: Record<string, unknown>;
};

export type PolicyListFilter = {
  namespace?: string;
  enabled?: boolean;
  limit?: number;
  offset?: number;
};

export type TargetList<T> = {
  targets: T[];
  count: number;
};

export type PolicyList = {
  policies: OrchestrationPolicy[];
  count: number;
};

export const SECONDS_PER_NANOSECOND = 1e-9;
const NANOSECONDS_PER_SECOND = 1_000_000_000;

/** Converts a Go time.Duration (nanoseconds) to whole seconds for display. */
export function durationToSeconds(nanoseconds: number): number {
  if (!Number.isFinite(nanoseconds)) {
    return 0;
  }
  return nanoseconds / NANOSECONDS_PER_SECOND;
}

/** Converts UI seconds to the nanosecond integer Go time.Duration expects. */
export function secondsToDuration(seconds: number): number {
  if (!Number.isFinite(seconds) || seconds < 0) {
    return 0;
  }
  return Math.round(seconds * NANOSECONDS_PER_SECOND);
}

// The orchestration handlers answer failures with `{"error": "...",
// "details": "..."}`, so surface the server's own message.
function failureMessage(body: string, path: string, status: number): string {
  if (body) {
    try {
      const parsed = JSON.parse(body) as { error?: unknown; details?: unknown; message?: unknown };
      const error = typeof parsed.error === 'string' ? parsed.error : '';
      const details = typeof parsed.details === 'string' ? parsed.details : '';
      if (error && details) {
        return `${error}: ${details}`;
      }
      if (error) {
        return error;
      }
      if (typeof parsed.message === 'string' && parsed.message) {
        return parsed.message;
      }
    } catch {
      // Non-JSON bodies fall through to the raw text.
    }

    return body;
  }

  return `Request failed for ${path} (HTTP ${status})`;
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const token = authService.getToken();
  const response = await fetch(buildApiUrl(path), {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...(options.headers || {}),
    },
  });

  const body = await response.text();

  if (!response.ok) {
    throw new Error(failureMessage(body, path, response.status));
  }

  // DELETE answers 204 with no body.
  if (!body) {
    return undefined as T;
  }

  return JSON.parse(body) as T;
}

function encodeId(id: string): string {
  return encodeURIComponent(id);
}

function base(): string {
  return '/api/orchestration';
}

function targetBody(target: AutoScalerTarget): Record<string, unknown> {
  return {
    id: target.id,
    type: target.type,
    enabled: target.enabled,
    ...(target.thresholds ? { thresholds: target.thresholds } : {}),
    ...(target.metadata ? { metadata: target.metadata } : {}),
  };
}

function healingBody(target: HealingTarget): Record<string, unknown> {
  return {
    id: target.id,
    type: target.type,
    name: target.name,
    enabled: target.enabled,
    ...(target.health_check_config ? { health_check_config: target.health_check_config } : {}),
    ...(target.recovery_config ? { recovery_config: target.recovery_config } : {}),
    ...(target.metadata ? { metadata: target.metadata } : {}),
  };
}

export const orchestrationApi = {
  getStatus: () => request<EngineStatus>(`${base()}/status`),

  autoscaling: {
    getStatus: () => request<AutoScalerStatus>(`${base()}/autoscaling/status`),
    listTargets: () => request<TargetList<AutoScalerTarget>>(`${base()}/autoscaling/targets`),
    createTarget: (target: AutoScalerTarget) =>
      request<AutoScalerTarget>(`${base()}/autoscaling/targets`, {
        method: 'POST',
        body: JSON.stringify(targetBody(target)),
      }),
    getTarget: (id: string) =>
      request<AutoScalerTarget>(`${base()}/autoscaling/targets/${encodeId(id)}`),
    updateTarget: (id: string, target: AutoScalerTarget) =>
      request<AutoScalerTarget>(`${base()}/autoscaling/targets/${encodeId(id)}`, {
        method: 'PUT',
        body: JSON.stringify(targetBody(target)),
      }),
    deleteTarget: (id: string) =>
      request<void>(`${base()}/autoscaling/targets/${encodeId(id)}`, { method: 'DELETE' }),
    getDecision: (id: string) =>
      request<ScalingDecision>(`${base()}/autoscaling/targets/${encodeId(id)}/decision`),
    getPrediction: (id: string, horizonMinutes?: number) => {
      const query =
        typeof horizonMinutes === 'number' && horizonMinutes > 0
          ? `?horizon=${Math.round(horizonMinutes)}`
          : '';
      return request<ResourcePrediction>(
        `${base()}/autoscaling/targets/${encodeId(id)}/prediction${query}`,
      );
    },
  },

  healing: {
    getStatus: () => request<HealingControllerStatus>(`${base()}/healing/status`),
    listTargets: () => request<TargetList<HealingTarget>>(`${base()}/healing/targets`),
    createTarget: (target: HealingTarget) =>
      request<HealingTarget>(`${base()}/healing/targets`, {
        method: 'POST',
        body: JSON.stringify(healingBody(target)),
      }),
    getTarget: (id: string) => request<HealingTarget>(`${base()}/healing/targets/${encodeId(id)}`),
    updateTarget: (id: string, target: HealingTarget) =>
      request<HealingTarget>(`${base()}/healing/targets/${encodeId(id)}`, {
        method: 'PUT',
        body: JSON.stringify(healingBody(target)),
      }),
    deleteTarget: (id: string) =>
      request<void>(`${base()}/healing/targets/${encodeId(id)}`, { method: 'DELETE' }),
    heal: (id: string, reason: string) =>
      request<HealingDecision>(`${base()}/healing/targets/${encodeId(id)}/heal`, {
        method: 'POST',
        body: JSON.stringify({ reason }),
      }),
    getHealth: (id: string) =>
      request<HealthStatus>(`${base()}/healing/targets/${encodeId(id)}/health`),
    getHistory: (id: string, limit?: number) => {
      const query = typeof limit === 'number' && limit > 0 ? `?limit=${Math.round(limit)}` : '';
      return request<{ history: HealingDecision[]; count: number }>(
        `${base()}/healing/targets/${encodeId(id)}/history${query}`,
      );
    },
  },

  placement: {
    create: (requestBody: PlacementRequest) =>
      request<PlacementDecision>(`${base()}/placement`, {
        method: 'POST',
        body: JSON.stringify(requestBody),
      }),
    // The server answers 501 until placement decisions are stored; the client
    // surfaces that message rather than pretending the lookup works.
    get: (id: string) => request<PlacementDecision>(`${base()}/placement/${encodeId(id)}`),
  },

  policies: {
    list: (filter: PolicyListFilter = {}) => {
      const params = new URLSearchParams();
      if (filter.namespace) params.set('namespace', filter.namespace);
      if (typeof filter.enabled === 'boolean') params.set('enabled', String(filter.enabled));
      if (typeof filter.limit === 'number') params.set('limit', String(filter.limit));
      if (typeof filter.offset === 'number') params.set('offset', String(filter.offset));
      const query = params.toString();
      return request<PolicyList>(`${base()}/policies${query ? `?${query}` : ''}`);
    },
    create: (policy: OrchestrationPolicy) =>
      request<OrchestrationPolicy>(`${base()}/policies`, {
        method: 'POST',
        body: JSON.stringify(policy),
      }),
    get: (id: string) => request<OrchestrationPolicy>(`${base()}/policies/${encodeId(id)}`),
    update: (id: string, policy: OrchestrationPolicy) =>
      request<OrchestrationPolicy>(`${base()}/policies/${encodeId(id)}`, {
        method: 'PUT',
        body: JSON.stringify(policy),
      }),
    remove: (id: string) =>
      request<void>(`${base()}/policies/${encodeId(id)}`, { method: 'DELETE' }),
    evaluate: (id: string, context: PolicyEvaluationContext) =>
      request<PolicyEvaluationResult>(`${base()}/policies/${encodeId(id)}/evaluate`, {
        method: 'POST',
        body: JSON.stringify(context),
      }),
    evaluateAll: (context: PolicyEvaluationContext) =>
      request<{ results: PolicyEvaluationResult[]; count: number }>(
        `${base()}/policies/evaluate-all`,
        {
          method: 'POST',
          body: JSON.stringify(context),
        },
      ),
    // The server validates the body and ignores the id segment, so an unsaved
    // policy is validated under the literal `new` id.
    validate: (id: string, policy: OrchestrationPolicy) =>
      request<PolicyValidationResult>(`${base()}/policies/${encodeId(id || 'new')}/validate`, {
        method: 'POST',
        body: JSON.stringify(policy),
      }),
  },
};

export type OrchestrationApi = typeof orchestrationApi;
