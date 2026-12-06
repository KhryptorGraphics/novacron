import { buildApiUrl, buildApiV1Url } from '@/lib/api/origin';
import type { ApiEnvelope, Pagination } from '@/lib/api/types';

// Pulls the message out of an api-server error body ({"error": "..."}), else
// the raw text.
async function describeFailure(response: Response): Promise<string> {
  const body = await response.text().catch(() => '');
  try {
    const parsed = JSON.parse(body) as { error?: unknown; message?: unknown };
    if (typeof parsed.error === 'string' && parsed.error) return parsed.error;
    if (typeof parsed.message === 'string' && parsed.message) return parsed.message;
  } catch {
    // Non-JSON bodies are reported as text.
  }
  return body || `Request failed (HTTP ${response.status})`;
}

// JSON client for the /api/* admin routes. The bearer token is read on every
// request: a token captured at module load would stay stale after login.
export class ApiClient {
  private async request<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      Accept: 'application/json',
      ...authTokenHeader(),
      ...((options.headers as Record<string, string>) || {}),
    };

    const response = await fetch(buildApiUrl(endpoint), { ...options, headers });
    if (!response.ok) {
      throw new ApiHttpError(response.status, `HTTP_${response.status}`, await describeFailure(response), endpoint);
    }
    if (response.status === 204) {
      return {} as T;
    }
    return response.json() as Promise<T>;
  }

  get<T>(endpoint: string): Promise<T> {
    return this.request<T>(endpoint, { method: 'GET' });
  }

  post<T>(endpoint: string, data?: unknown): Promise<T> {
    return this.request<T>(endpoint, { method: 'POST', body: data === undefined ? null : JSON.stringify(data) });
  }

  put<T>(endpoint: string, data?: unknown): Promise<T> {
    return this.request<T>(endpoint, { method: 'PUT', body: data === undefined ? null : JSON.stringify(data) });
  }

  delete<T>(endpoint: string): Promise<T> {
    return this.request<T>(endpoint, { method: 'DELETE' });
  }
}

export const apiClient = new ApiClient();

// ----- Core-mode typed API helpers (/api/v1/*) -----

function withParams(path: string, params?: Record<string, string | number | undefined>): string {
  const url = new URL(buildApiV1Url(path));
  const sp = new URLSearchParams();
  if (params) {
    for (const [k,v] of Object.entries(params)) if (v !== undefined && v !== null && v !== '') sp.set(k, String(v));
  }
  url.search = sp.toString();
  return url.toString();
}

function parsePaginationHeader(res: Response): Pagination | undefined {
  const raw = res.headers.get('X-Pagination');
  if (!raw) return undefined;
  try { return JSON.parse(raw) as Pagination; } catch { return undefined; }
}

export class ApiHttpError extends Error {
  status: number; code: string; url: string;
  constructor(status: number, code: string, message: string, url: string) { super(message); this.status=status; this.code=code; this.url=url; }
}

// Bearer auth for the core-mode helpers. The canonical api-server authenticates via
// `Authorization: Bearer <jwt>`. Send no custom headers outside the server's CORS
// allow-list (Content-Type, Authorization, X-Request-ID): a cross-origin preflight
// would fail. Roles come from the token, never from a request header.
function authTokenHeader(): Record<string, string> {
  const token = typeof window !== 'undefined' ? window.localStorage.getItem('novacron_token') : null;
  return token ? { Authorization: `Bearer ${token}` } : {};
}

/**
 * GET helper for core mode.
 * @param path API path starting with "/" relative to API_BASE
 * @param params Optional query string parameters
 * @param _opts Kept for call-site compatibility; the role comes from the token
 * @returns ApiEnvelope<T> with pagination populated from X-Pagination header if present
 */
export async function apiGet<T>(path: string, params?: Record<string, string | number | undefined>, _opts?: { role?: 'viewer' | 'operator' | undefined }): Promise<ApiEnvelope<T>> {
  try {
    const url = withParams(path, params);
    const res = await fetch(url, { method: 'GET', headers: { Accept: 'application/json', ...authTokenHeader() }, credentials: 'include' });
    
    if (!res.ok) {
      return { data: null, error: { code: `HTTP_${res.status}`, message: await describeFailure(res) } };
    }
    
    const env = await res.json() as ApiEnvelope<T>;
    const pg = parsePaginationHeader(res); if (pg) env.pagination = pg;
    if (env.error) throw new ApiHttpError(res.status, env.error.code, env.error.message, url);
    return env;
  } catch (error) {
    return { data: null, error: { code: 'FETCH_ERROR', message: error instanceof Error ? error.message : 'Unknown error' } };
  }
}

/**
 * POST helper for core mode.
 * @param path API path starting with "/" relative to API_BASE
 * @param body Optional JSON body (will be JSON.stringified if provided)
 * @param _opts Kept for call-site compatibility; the role comes from the token
 * @returns ApiEnvelope<T>
 */
export async function apiPost<T>(path: string, body?: unknown, _opts?: { role?: 'viewer' | 'operator' | undefined }): Promise<ApiEnvelope<T>> {
  const url = buildApiV1Url(path);
  const res = await fetch(url, { method: 'POST', headers: { Accept: 'application/json', 'Content-Type': 'application/json', ...authTokenHeader() }, body: body!==undefined?JSON.stringify(body):null, credentials: 'include' });
  const raw = await res.text();
  let parsed: unknown = null;
  try { parsed = raw ? JSON.parse(raw) : null; } catch { parsed = null; }
  // api-server errors are {"error": "<message>"}; the envelope form carries {code, message}.
  const err = (parsed as { error?: unknown } | null)?.error;
  if (!res.ok || err) {
    const message = typeof err === 'string' ? err
      : (err as { message?: string } | undefined)?.message || raw || `Request failed (HTTP ${res.status})`;
    const code = (err as { code?: string } | undefined)?.code || `HTTP_${res.status}`;
    throw new ApiHttpError(res.status, code, message, url);
  }
  return parsed as ApiEnvelope<T>;
}
