import { apiGet, apiPost } from './client';
import { buildApiV1Url } from './origin';
import type { VM } from './types';

export type ListVMsParams = {
  page?: number | undefined;
  pageSize?: number | undefined;
  sortBy?: 'name' | 'createdAt' | 'state' | undefined;
  sortDir?: 'asc' | 'desc' | undefined;
  state?: string | undefined;
  nodeId?: string | undefined;
  q?: string | undefined;
};

export type CreateVMBody = {
  name: string;
  type?: string | undefined;      // VMType / driver, e.g. "kvm" (multi-arch selector)
  cpu?: number | undefined;       // vCPU shares
  memory?: number | undefined;    // MB (backend expects megabytes)
  disk?: number | undefined;      // GB
  image?: string | undefined;
  tags?: Record<string, string> | undefined;
  network_id?: string | undefined; // catalog network (GET /networks) to bridge the primary NIC onto
};

export const listVMs = (params?: ListVMsParams) => apiGet<VM[]>('/vms', params);
export const getVM = (id: string) => apiGet<VM>(`/vms/${id}`);
export const createVM = (body: CreateVMBody) => apiPost<VM>('/vms', body, { role: 'operator' });
export const postVMAction = (id: string, action: 'start' | 'stop' | 'restart' | 'pause' | 'resume', opts?: { role?: 'viewer'|'operator' | undefined }) =>
  apiPost<VM>(`/vms/${id}/${action}`, undefined, opts);

// VM disk backups (backend/cmd/api-server/vm_backups.go): full qcow2 copies of a
// KVM guest's disk, taken with the guest paused. A backup restores only on the
// node that holds its file.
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

// These routes answer bare JSON and `{"error": "..."}` on failure, unlike the
// enveloped apiGet/apiPost helpers above.
async function backupRequest<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = typeof window !== 'undefined' ? window.localStorage.getItem('novacron_token') : null;
  const response = await fetch(buildApiV1Url(path), {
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

export const listVMBackups = async (vmId: string): Promise<VMBackup[]> => {
  const payload = await backupRequest<{ backups?: VMBackup[] } | null>(`/vms/${encodeURIComponent(vmId)}/backups`);
  const backups = payload?.backups;
  return Array.isArray(backups) ? backups : [];
};

export const backupVM = (vmId: string) =>
  backupRequest<{ backup_id: string; status: VMBackupStatus }>(`/vms/${encodeURIComponent(vmId)}/backups`, { method: 'POST' });

export const restoreVMBackup = (backupId: string, name: string) =>
  backupRequest<RestoredVM>(`/backups/${encodeURIComponent(backupId)}/restore`, {
    method: 'POST',
    body: JSON.stringify({ name }),
  });

export const deleteVMBackup = (backupId: string) =>
  backupRequest<{ id: string; status: string }>(`/backups/${encodeURIComponent(backupId)}`, { method: 'DELETE' });
