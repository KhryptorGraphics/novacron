/**
 * @jest-environment node
 */
import { NextRequest } from 'next/server';

import { buildContentSecurityPolicy, middleware } from '@/middleware';

function directive(policy: string, name: string): string[] {
  const entry = policy.split('; ').find((part) => part.startsWith(`${name} `));
  return entry ? entry.split(' ').slice(1) : [];
}

describe('Content-Security-Policy', () => {
  const env = process.env;

  afterEach(() => {
    process.env = env;
  });

  it('allows scripts only by nonce in production and forbids framing and plugins', () => {
    process.env = { ...env, NEXT_PUBLIC_API_URL: '', NEXT_PUBLIC_WS_URL: '' };
    const policy = buildContentSecurityPolicy('abc', 'https://app.example', false);

    expect(directive(policy, 'script-src')).toEqual(["'self'", "'nonce-abc'", "'strict-dynamic'"]);
    expect(directive(policy, 'frame-ancestors')).toEqual(["'none'"]);
    expect(directive(policy, 'object-src')).toEqual(["'none'"]);
    expect(policy).not.toContain('unsafe-eval');
  });

  it('limits connect-src to this origin and the configured API and WebSocket origins', () => {
    process.env = {
      ...env,
      NEXT_PUBLIC_API_URL: 'https://api.example:8443/base',
      NEXT_PUBLIC_WS_URL: 'wss://ws.example',
    };
    const connect = directive(buildContentSecurityPolicy('n', 'https://app.example', false), 'connect-src');

    expect(connect.sort()).toEqual(
      ["'self'", 'wss://app.example', 'https://api.example:8443', 'wss://api.example:8443', 'wss://ws.example'].sort(),
    );
  });

  it('ignores an unparsable API URL instead of widening connect-src', () => {
    process.env = { ...env, NEXT_PUBLIC_API_URL: 'not a url', NEXT_PUBLIC_WS_URL: '' };
    const connect = directive(buildContentSecurityPolicy('n', 'http://localhost:8092', false), 'connect-src');

    expect(connect).toEqual(["'self'", 'ws://localhost:8092']);
  });

  it('adds unsafe-eval only in development', () => {
    expect(directive(buildContentSecurityPolicy('n', 'http://localhost', true), 'script-src')).toContain("'unsafe-eval'");
  });

  it('sends a fresh nonce on every response and forwards it to the renderer', () => {
    const first = middleware(new NextRequest('https://app.example/dashboard'));
    const second = middleware(new NextRequest('https://app.example/dashboard'));
    const nonceOf = (header: string | null) => /'nonce-([^']+)'/.exec(header || '')?.[1];

    const firstNonce = nonceOf(first.headers.get('Content-Security-Policy'));
    expect(firstNonce).toBeTruthy();
    expect(firstNonce).not.toBe(nonceOf(second.headers.get('Content-Security-Policy')));
    expect(first.headers.get('x-middleware-request-x-nonce')).toBe(firstNonce);
  });
});
