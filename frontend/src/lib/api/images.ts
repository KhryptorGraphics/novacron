import { useQuery } from '@tanstack/react-query';

import { buildApiUrl } from '@/lib/api/origin';
import { authService } from '@/lib/auth';

// Disk images in a node's image directory (GET /api/images?node_id=<id>).
// A VM's `image` is the bare `name` of one of these; the server rejects host
// paths and URLs with 400.
export type DiskImage = {
  name: string;
  size_bytes: number;
  format: string;
};

export async function listImages(nodeId?: string): Promise<DiskImage[]> {
  const path = nodeId ? `/api/images?node_id=${encodeURIComponent(nodeId)}` : '/api/images';
  const token = authService.getToken();
  const response = await fetch(buildApiUrl(path), {
    headers: {
      Accept: 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
  });
  const body = await response.text();
  let payload: { images?: unknown; error?: unknown } | null = null;
  try {
    payload = body ? JSON.parse(body) : null;
  } catch {
    // Non-JSON error bodies are reported as text below.
  }
  if (!response.ok) {
    const message = typeof payload?.error === 'string' && payload.error ? payload.error : body;
    throw new Error(message || `Listing images failed (HTTP ${response.status})`);
  }
  const images = payload?.images;
  return Array.isArray(images) ? (images as DiskImage[]) : [];
}

export function useNodeImages(nodeId: string | undefined, enabled = true) {
  return useQuery({
    queryKey: ['images', nodeId ?? ''],
    queryFn: () => listImages(nodeId),
    enabled,
    staleTime: 30_000,
    retry: false,
  });
}

export function formatImageSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) {
    return '';
  }
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(value >= 10 || unit === 0 ? 0 : 1)} ${units[unit]}`;
}
