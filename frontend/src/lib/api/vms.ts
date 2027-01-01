import { apiGet, apiPost } from './client';
import { buildApiUrl, buildApiV1Url } from './origin';
import type { VM } from './types';

// GET /vms is paged: ?limit= (1..1000, server default 100) and ?offset=;
// ?state= filters on the stored state and ?q= on a case-insensitive
// substring of the name.
export type ListVMsParams = {
  limit?: number | undefined;
  offset?: number | undefined;
  state?: string | undefined;
  q?: string | undefined;
};

export type VMPage = {
  vms: VM[];
  limit: number;
  offset: number;
  has_more: boolean;
};

// The largest page GET /vms serves.
export const VM_PAGE_MAX = 1000;

// POST /vms body (docs/CANONICAL_CONTRACT_MATRIX.md, "POST /api/v1/vms").
// `image` is the bare FILE NAME of a boot image in the creating node's images
// directory (GET /api/images); empty means a blank disk. `node_id` empty/"auto"
// best-fits across the fabric, a peer id dispatches there, and `network_id`
// forces local placement because a catalog bridge exists on one node only.
// `pci_devices` (host BDFs, admins only, each in the creating node's
// NOVACRON_PCI_ALLOWLIST) also keeps automatic placement on that node.
export type CreateVMBody = {
  name: string;
  vcpus?: number | undefined;        // 1..256
  cpu_shares?: number | undefined;
  memory_mb?: number | undefined;
  disk_size_gb?: number | undefined;
  image?: string | undefined;
  tags?: Record<string, string> | undefined;
  node_id?: string | undefined;
  network_id?: string | undefined;
  pci_devices?: string[] | undefined;
};

export type CreatedVM = VM & {
  status?: string;
  vcpus?: number;
  memory_mb?: number;
  disk_gb?: number;
  placed_on?: string;
  placed_by?: string;
};

export const listVMs = (params?: ListVMsParams) => apiGet<VMPage>('/vms', params);
export const getVM = (id: string) => apiGet<VM>(`/vms/${id}`);
export const createVM = (body: CreateVMBody) =>
  bareRequest<CreatedVM>('/vms', { method: 'POST', body: JSON.stringify(body) });
export const postVMAction = (id: string, action: 'start' | 'stop' | 'restart' | 'pause' | 'resume', opts?: { role?: 'viewer'|'operator' | undefined }) =>
  apiPost<VM>(`/vms/${id}/${action}`, undefined, opts);

// VM disk backups (backend/cmd/api-server/vm_backups.go): full qcow2 copies of a
// KVM guest's disk, taken with the guest paused. The node holding a backup
// restores it locally or streams it to a peer node that restores it there
// (backend/cmd/api-server/backup_transfer.go).
export type VMBackupStatus = 'running' | 'completed' | 'failed';

export type VMBackup = {
  id: string;
  vm_id: string;
  vm_name: string;
  organization_id: string | null;
  node_id: string;
  size_bytes: number;
  sha256: string;
  status: VMBackupStatus;
  error: string;
  created_at: string;
  completed_at: string | null;
  path?: string;
};

export type RestoredVM = {
  id: string;
  name: string;
  state: string;
  node_id: string;
  restored_from: string;
};

// A fabric node a backup can be restored on (GET /api/cluster/nodes).
export type RestoreTargetNode = {
  node_id: string;
  reachable: boolean;
};

// DELETE /vms/{id}: removes the guest, then its row; a driver failure keeps the
// row and answers 500.
export const deleteVM = (id: string) =>
  bareRequest<{ id: string; status: string }>(`/vms/${encodeURIComponent(id)}`, { method: 'DELETE' });

// GET /vms/{id}/metrics is the newest vm_metrics sample (percentages 0-100);
// 204 when the VM has no sample yet.
export type VMMetrics = {
  id: string;
  cpu_usage: number;
  memory_usage: number;
};

export const getVMMetrics = (id: string) =>
  bareRequest<VMMetrics | null>(`/vms/${encodeURIComponent(id)}/metrics`);

// GET /vms/{id}/metrics/history averages the samples of the range into bins of
// step_seconds, oldest first; a bin without samples is absent and null means
// nothing was measured in it.
export type VMMetricsRange = '1h' | '6h' | '24h' | '7d';

export type VMMetricsHistory = {
  id: string;
  range: VMMetricsRange;
  step_seconds: number;
  points: { timestamp: string; cpu_usage: number | null; memory_usage: number | null }[];
};

export const getVMMetricsHistory = (id: string, range: VMMetricsRange) =>
  bareRequest<VMMetricsHistory>(`/vms/${encodeURIComponent(id)}/metrics/history?range=${range}`);

// GET /networks returns a bare array of catalog networks (host bridges of this
// node). Attaching one forces local placement.
export type CatalogNetwork = {
  id: string;
  name: string;
  bridge?: string;
  cidr?: string;
  shared?: boolean;
  organization_id?: string;
  vm_count?: number;
};

export const listNetworks = async (): Promise<CatalogNetwork[]> => {
  const payload = await bareRequest<unknown>('/networks');
  if (Array.isArray(payload)) {
    return payload as CatalogNetwork[];
  }
  const networks = (payload as { networks?: unknown } | null)?.networks;
  return Array.isArray(networks) ? (networks as CatalogNetwork[]) : [];
};

// These routes answer bare JSON and `{"error": "..."}` on failure, unlike the
// enveloped apiGet/apiPost helpers above.
async function bareRequest<T>(path: string, init: RequestInit = {}, url: string = buildApiV1Url(path)): Promise<T> {
  const token = typeof window !== 'undefined' ? window.localStorage.getItem('novacron_token') : null;
  const response = await fetch(url, {
    ...init,
    headers: {
      Accept: 'application/json',
      'Content-Type': 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
  });
  const text = await response.text();
  let body: unknown = null;
  if (text) {
    try {
      body = JSON.parse(text);
    } catch {
      body = null;
    }
  }
  if (!response.ok) {
    const message =
      body && typeof body === 'object' && 'error' in body && typeof body.error === 'string'
        ? body.error
        : text || `Request failed for ${path} (HTTP ${response.status})`;
    throw new Error(message);
  }
  return body as T;
}

// The backup routes use the same bare-JSON shape; keep the historical name.
const backupRequest = bareRequest;

export const listVMBackups = async (vmId: string): Promise<VMBackup[]> => {
  const payload = await backupRequest<{ backups?: VMBackup[] } | null>(`/vms/${encodeURIComponent(vmId)}/backups`);
  const backups = payload?.backups;
  return Array.isArray(backups) ? backups : [];
};

export const backupVM = (vmId: string) =>
  backupRequest<{ backup_id: string; status: VMBackupStatus }>(`/vms/${encodeURIComponent(vmId)}/backups`, { method: 'POST' });

// nodeId empty restores on the node holding the backup; a peer's id has the
// holder stream the file to that peer, which verifies and restores it.
export const restoreVMBackup = (backupId: string, name: string, nodeId?: string) =>
  backupRequest<RestoredVM>(`/backups/${encodeURIComponent(backupId)}/restore`, {
    method: 'POST',
    body: JSON.stringify(nodeId ? { name, node_id: nodeId } : { name }),
  });

export const listRestoreTargetNodes = async (): Promise<RestoreTargetNode[]> => {
  const payload = await backupRequest<{ nodes?: RestoreTargetNode[] } | null>(
    '/cluster/nodes',
    {},
    buildApiUrl('/api/cluster/nodes'),
  );
  const nodes = payload?.nodes;
  return Array.isArray(nodes) ? nodes.map((n) => ({ node_id: n.node_id, reachable: Boolean(n.reachable) })) : [];
};

export const deleteVMBackup = (backupId: string) =>
  backupRequest<{ id: string; status: string }>(`/backups/${encodeURIComponent(backupId)}`, { method: 'DELETE' });
