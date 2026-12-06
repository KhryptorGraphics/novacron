import { NextResponse, type NextRequest } from 'next/server';

// Content-Security-Policy with a per-request nonce. Next.js reads the nonce
// from the request's CSP header and puts it on the inline scripts it emits;
// the root layout passes it to next-themes' inline script.

function originOf(value: string | undefined): string | null {
  if (!value) {
    return null;
  }
  try {
    return new URL(value).origin;
  } catch {
    return null;
  }
}

function webSocketOriginOf(origin: string): string {
  return origin.replace(/^http:/, 'ws:').replace(/^https:/, 'wss:');
}

export function buildContentSecurityPolicy(nonce: string, requestOrigin: string, isDev: boolean): string {
  const apiOrigin = originOf(process.env.NEXT_PUBLIC_API_URL);
  const wsOrigin = originOf(process.env.NEXT_PUBLIC_WS_URL);
  const connect = new Set<string>(["'self'", webSocketOriginOf(requestOrigin)]);
  if (apiOrigin) {
    connect.add(apiOrigin);
    connect.add(webSocketOriginOf(apiOrigin));
  }
  if (wsOrigin) {
    connect.add(wsOrigin);
  }

  return [
    "default-src 'self'",
    // React Refresh evaluates code in development only.
    `script-src 'self' 'nonce-${nonce}' 'strict-dynamic'${isDev ? " 'unsafe-eval'" : ''}`,
    // Radix, framer-motion and recharts set style attributes at runtime.
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self' data:",
    `connect-src ${Array.from(connect).join(' ')}`,
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
  ].join('; ');
}

export function middleware(request: NextRequest) {
  const nonce = btoa(crypto.randomUUID());
  const policy = buildContentSecurityPolicy(
    nonce,
    request.nextUrl.origin,
    process.env.NODE_ENV === 'development',
  );

  const requestHeaders = new Headers(request.headers);
  requestHeaders.set('x-nonce', nonce);
  requestHeaders.set('Content-Security-Policy', policy);

  const response = NextResponse.next({ request: { headers: requestHeaders } });
  response.headers.set('Content-Security-Policy', policy);
  return response;
}

export const config = {
  matcher: [
    // Pages only: static assets and the image route carry no inline script.
    {
      source: '/((?!_next/static|_next/image|favicon.ico).*)',
      missing: [
        { type: 'header', key: 'next-router-prefetch' },
        { type: 'header', key: 'purpose', value: 'prefetch' },
      ],
    },
  ],
};
