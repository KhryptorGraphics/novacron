function trimTrailingSlash(value: string): string {
  return value.replace(/\/+$/, '');
}

function originFromUrl(value: string): string {
  try {
    const url = new URL(value);
    return `${url.protocol}//${url.host}`;
  } catch {
    return trimTrailingSlash(value);
  }
}

function toWebSocketOrigin(value: string): string {
  return value.replace(/^http:/, 'ws:').replace(/^https:/, 'wss:');
}

// Default to same-origin when no env var is provided.
// In the browser, window.location.origin gives us the current origin.
// During SSR/build, process.env.NEXT_PUBLIC_API_URL may be undefined, so we use '' which
// will resolve to same-origin when used with URL constructor in buildApiUrl/buildWebSocketUrls.
const configuredApiOrigin = process.env.NEXT_PUBLIC_API_URL || (typeof window !== 'undefined' ? window.location.origin : '');
const deprecatedWsOrigin = process.env.NEXT_PUBLIC_WS_URL;

export const API_ORIGIN = originFromUrl(configuredApiOrigin);
export const API_V1_BASE = `${API_ORIGIN}/api/v1`;
export const WS_ORIGIN = deprecatedWsOrigin
  ? originFromUrl(deprecatedWsOrigin)
  : toWebSocketOrigin(API_ORIGIN);

function normalizePath(path: string): string {
  if (!path.startsWith('/')) {
    return `/${path}`;
  }

  return path;
}

function replacePrefix(path: string, source: string, target: string): string | null {
  if (!path.startsWith(source)) {
    return null;
  }

  return `${target}${path.slice(source.length)}`;
}

export function buildApiUrl(path: string): string {
  if (/^https?:\/\//.test(path)) {
    return path;
  }

  return new URL(normalizePath(path), `${API_ORIGIN}/`).toString();
}

export function buildApiV1Url(path: string): string {
  if (/^https?:\/\//.test(path)) {
    return path;
  }

  return new URL(`api/v1${normalizePath(path)}`, `${API_ORIGIN}/`).toString();
}

export function buildWebSocketUrls(path: string): string[] {
  if (/^wss?:\/\//.test(path)) {
    return [path];
  }

  const normalized = normalizePath(path);

  // Deferred channels (canonical contract matrix, "Deferred channels"): the
  // server does not serve them. Return no candidates so callers fail closed
  // instead of opening a speculative connection to a dead path.
  if (
    normalized === '/api/ws/admin' ||
    normalized === '/admin/ws' ||
    normalized === '/ws/events/v1' ||
    normalized.startsWith('/api/ws/vms') ||
    normalized.startsWith('/api/ws/network') ||
    normalized.startsWith('/api/ws/storage') ||
    normalized.startsWith('/api/ws/jobs') ||
    normalized.startsWith('/api/ws/ai')
  ) {
    return [];
  }

  const candidates = new Set<string>([normalized]);

  switch (true) {
    case normalized === '/api/ws/security/events':
      candidates.add('/api/security/events/stream');
      break;
    case normalized === '/api/security/events/stream':
      candidates.add('/api/ws/security/events');
      break;
    case normalized.startsWith('/api/ws/alerts'):
      candidates.add(normalized.replace('/api/ws/alerts', '/ws/alerts'));
      break;
    case normalized.startsWith('/api/ws/metrics'):
      candidates.add(normalized.replace('/api/ws/metrics', '/ws/metrics'));
      break;
    case normalized === '/api/ws/logs':
      candidates.add('/ws/logs');
      break;
  }

  const consoleFallback = replacePrefix(normalized, '/api/ws/console/', '/ws/console/');
  if (consoleFallback) {
    candidates.add(consoleFallback);
  }

  const logsFallback = replacePrefix(normalized, '/api/ws/logs/', '/ws/logs/');
  if (logsFallback) {
    candidates.add(logsFallback);
  }

  return Array.from(candidates).map((candidate) =>
    new URL(candidate, `${WS_ORIGIN}/`).toString(),
  );
}
