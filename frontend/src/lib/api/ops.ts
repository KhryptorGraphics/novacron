import { buildApiUrl, buildApiV1Url, buildWebSocketUrls } from '@/lib/api/origin';
import { authService } from '@/lib/auth';

// Admin operations surface: the alert store, cluster/node maintenance, the
// admin-only work-unit console, the node-wide backup inventory and the
// api-server log stream. Shapes mirror backend/cmd/api-server (node_admin.go,
// fabric_work_units.go, vm_backups.go, cluster.go) and
// backend/api/websocket/handlers.go LogMessage.

export type StoredAlert = {
  id: string;
  type: string;
  data?: Record<string, unknown>;
  timestamp: string;
  acknowledged?: boolean;
  acknowledged_by?: string;
  acknowledged_at?: string;
};

export type ClusterAggregate = {
  cores: number;
  mem_total_mb: number;
  mem_allocated_mb: number;
  storage_total_gb: number;
  storage_free_gb: number;
  vm_count?: number;
  nodes_reachable: number;
  nodes_total: number;
};

export type ClusterNode = {
  node_id: string;
  addr?: string;
  arch: string;
  cores: number;
  mem_total_mb: number;
  mem_allocated_mb: number;
  storage_total_gb: number;
  storage_free_gb: number;
  vm_count?: number;
  reachable: boolean;
  link: ClusterLinkProfile | null;
};

export type ClusterSummary = {
  nodes: ClusterNode[];
  aggregate: ClusterAggregate;
  note?: string;
};

export type LinkDirection = {
  throughput_bps: number;
  probe_bytes: number;
  measured_at: string;
  stale: boolean;
};

export type ClusterLinkProfile = {
  rtt_ms: number;
  last_heartbeat: string;
  rtt_stale: boolean;
  inbound?: LinkDirection;
  outbound?: LinkDirection;
  stale: boolean;
};

export type ClusterLink = {
  node_id: string;
  reachable: boolean;
  addr?: string;
  rtt_ms?: number;
  rtt_stale?: boolean;
  last_heartbeat?: string;
  stale?: boolean;
  inbound?: LinkDirection;
  outbound?: LinkDirection;
};

export type NodeDetail = {
  node_id: string;
  drain_state: 'active' | 'draining' | 'drained' | string;
  // Finished job VMs are not counted; running jobs are.
  vm_count: number;
  jobs_running: number;
};

export type NodeActivation = {
  node_id: string;
  drain_state: string;
  migrations_cancelled: number;
  vms_restored: number;
};

export type DrainResult = {
  node_id: string;
  drain_state: string;
  migration_ids: string[];
  vms_total: number;
  vms_queued: number;
  vms_unplaced: number;
  vms_duplicating: number;
  jobs_running: number;
};

export type WorkUnitLimits = {
  memory_mb?: number;
  cpus?: number;
  pids?: number;
};

export type WorkUnitSubmission = {
  name?: string;
  command: string;
  args?: string[];
  env?: Record<string, string>;
  artifact_hashes: string[];
  node_id?: string;
  memory_mb?: number;
  vcpus?: number;
  attempt_limit?: number;
  limits?: WorkUnitLimits;
};

export type WorkUnitSummary = {
  work_unit_id: string;
  job_id: string;
  vm_id: string;
  node_id: string;
  status: string;
  attempts: number;
  attempt_limit: number;
  artifact_hashes: string[];
  input_bytes: number;
};

export type WorkUnitCheckpoint = {
  available: boolean;
  size_bytes: number;
};

export type WorkUnitDetail = {
  work_unit_id: string;
  job_id: string;
  vm_id: string;
  node_id: string;
  name: string;
  command: string;
  status: string;
  error: string;
  attempts: number;
  attempt_limit: number;
  artifact_hashes: string[];
  input_bytes: number;
  checkpoint: WorkUnitCheckpoint;
  checkpoint_state: string;
  created_at: string;
  exit_reason?: string;
  logs?: { stdout: string; stderr: string };
  logs_error?: string;
};

export type WorkUnitRetry = {
  work_unit_id: string;
  status: string;
  attempts: number;
  attempt_limit: number;
  checkpoint: WorkUnitCheckpoint;
};

export type BackupRecord = {
  id: string;
  vm_id: string;
  vm_name: string;
  organization_id: string | null;
  node_id: string;
  size_bytes: number;
  sha256: string;
  status: 'running' | 'completed' | 'failed' | string;
  error: string;
  created_at: string;
  completed_at: string | null;
  // The host path is an admin-only detail.
  path?: string;
};

export type BackupImportEntry = {
  backup_id: string;
  vm_name?: string;
  reason?: string;
};

export type BackupImportResult = {
  imported: BackupImportEntry[];
  skipped: BackupImportEntry[];
  rejected: BackupImportEntry[];
};

export type LogEntry = {
  type: string;
  source: string;
  level: string;
  message: string;
  timestamp: string;
  component?: string;
  vm_id?: string;
  labels?: Record<string, string>;
};

// OpsApiError keeps the HTTP status so callers can distinguish a 409 ("already
// draining", "backup is still running") from a real failure.
export class OpsApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'OpsApiError';
    this.status = status;
  }
}

// The routes answer failures with `{"error": "..."}`, so surface that message
// instead of the raw status when the body carries one.
async function describeFailure(response: Response, path: string): Promise<string> {
  const body = await response.text();

  if (body) {
    try {
      const parsed = JSON.parse(body) as { error?: unknown; message?: unknown };
      if (typeof parsed.error === 'string' && parsed.error) {
        return parsed.error;
      }
      if (typeof parsed.message === 'string' && parsed.message) {
        return parsed.message;
      }
    } catch {
      // Non-JSON bodies fall through to the raw text.
    }

    return body;
  }

  return `Request failed for ${path} (HTTP ${response.status})`;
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

  if (!response.ok) {
    throw new OpsApiError(await describeFailure(response, path), response.status);
  }

  return response.json() as Promise<T>;
}

export const opsApi = {
  // GET /api/v1/monitoring/alerts (admin sees every organization's alerts).
  listAlerts: async (): Promise<StoredAlert[]> => {
    const payload = await request<StoredAlert[] | null>(buildApiV1Url('/monitoring/alerts'));
    return Array.isArray(payload) ? payload : [];
  },

  getCluster: () => request<ClusterSummary>('/api/cluster'),

  listClusterLinks: async (): Promise<ClusterLink[]> => {
    const payload = await request<{ links?: ClusterLink[] } | null>('/api/cluster/links');
    const links = payload?.links;
    return Array.isArray(links) ? links : [];
  },

  getNode: (nodeId: string) => request<NodeDetail>(`/api/nodes/${encodeURIComponent(nodeId)}`),

  drainNode: (nodeId: string) =>
    request<DrainResult>(`/api/nodes/${encodeURIComponent(nodeId)}/drain`, { method: 'POST' }),

  activateNode: (nodeId: string) =>
    request<NodeActivation>(`/api/nodes/${encodeURIComponent(nodeId)}/activate`, { method: 'POST' }),

  // Work-unit submission runs a native process on the node, so the route
  // requires the trusted-operator opt-in marker (see fabric_jobs.go).
  submitWorkUnit: (body: WorkUnitSubmission) =>
    request<WorkUnitSummary>('/api/compute/work-units', {
      method: 'POST',
      body: JSON.stringify(body),
      headers: { 'X-NovaCron-Trusted-Operator': '1' },
    }),

  getWorkUnit: (workUnitId: string) =>
    request<WorkUnitDetail>(`/api/compute/work-units/${encodeURIComponent(workUnitId)}`),

  retryWorkUnit: (workUnitId: string) =>
    request<WorkUnitRetry>(`/api/compute/work-units/${encodeURIComponent(workUnitId)}/retry`, {
      method: 'POST',
    }),

  listBackups: async (): Promise<BackupRecord[]> => {
    const payload = await request<{ backups?: BackupRecord[] } | null>('/api/backups');
    const backups = payload?.backups;
    return Array.isArray(backups) ? backups : [];
  },

  getBackup: (backupId: string) => request<BackupRecord>(`/api/backups/${encodeURIComponent(backupId)}`),

  importBackups: () => request<BackupImportResult>('/api/backups/import', { method: 'POST' }),
};

// The admin log stream. `level` and `components` are the server-side filters
// documented for GET /api/ws/logs; the panel also applies them client-side so
// entries already received follow a filter change immediately.
export function buildLogStreamUrl(level: string, components: string): string | null {
  const [base] = buildWebSocketUrls('/api/ws/logs');
  if (!base) {
    return null;
  }
  const params = new URLSearchParams();
  if (level) {
    params.set('level', level);
  }
  if (components.trim()) {
    params.set('components', components.trim());
  }
  const query = params.toString();
  return query ? `${base}?${query}` : base;
}

// filterLogs applies the same level/components predicates the server uses, so
// a filter change narrows entries already on screen without waiting for a
// reconnect. Level matching is at-or-above the selected severity.
const LEVEL_RANK: Record<string, number> = {
  debug: 10,
  info: 20,
  warn: 30,
  warning: 30,
  error: 40,
};

export function filterLogs(
  entries: LogEntry[],
  filters: { level: string; components: string },
): LogEntry[] {
  const minRank = LEVEL_RANK[filters.level.toLowerCase()] ?? 0;
  const wanted = filters.components
    .split(',')
    .map((part) => part.trim().toLowerCase())
    .filter(Boolean);

  return entries.filter((entry) => {
    if (minRank > 0) {
      const rank = LEVEL_RANK[(entry.level || '').toLowerCase()] ?? 0;
      if (rank < minRank) {
        return false;
      }
    }
    if (wanted.length > 0) {
      const component = (entry.component || '').toLowerCase();
      if (!wanted.some((name) => component === name || component.includes(name))) {
        return false;
      }
    }
    return true;
  });
}
