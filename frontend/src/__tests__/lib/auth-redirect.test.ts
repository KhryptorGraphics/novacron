import authService, { safeRedirectPath, AdmissionResponse, SessionResponse, UserResponse } from '../../lib/auth';

const admitted: AdmissionResponse[] = [{ admitted: true, state: 'active', clusterId: 'local', selected: true }];

describe('safeRedirectPath', () => {
  it.each([
    ['javascript:alert(document.domain)'],
    ['JaVaScRiPt:alert(1)'],
    ['https://evil.example/phish'],
    ['//evil.example/x'],
    ['/\\evil.example'],
    ['/\t/evil.example'],
    ['dashboard'],
    [''],
    [null],
    [undefined],
  ])('rejects %p', (value) => {
    expect(safeRedirectPath(value as string | null | undefined)).toBeNull();
  });

  it.each([['/dashboard'], ['/vms'], ['/marketplace/orders?tab=sales#top']])('accepts %p', (value) => {
    expect(safeRedirectPath(value)).toBe(value);
  });
});

describe('authService.resolvePostLoginPath', () => {
  it.each([
    ['javascript:alert(1)', '/dashboard'],
    ['https://evil.example', '/dashboard'],
    ['//evil.example', '/dashboard'],
    ['/\\evil.example', '/dashboard'],
    ['/dashboard', '/dashboard'],
    ['/vms', '/vms'],
  ])('maps requested %p to %p', (requested, expected) => {
    expect(authService.resolvePostLoginPath(admitted, null, requested)).toBe(expected);
  });

  it('sends a user without an admitted membership to cluster access whatever was requested', () => {
    expect(authService.resolvePostLoginPath([{ admitted: false }], null, '/vms')).toBe('/cluster/access');
  });
});

describe('OAuth state', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    window.localStorage.clear();
  });

  it('accepts the stored value once and then never again', () => {
    const state = authService.beginOAuthState();
    expect(state).toMatch(/^[0-9a-f]{64}$/);
    expect(authService.consumeOAuthState(state)).toBe(true);
    expect(authService.consumeOAuthState(state)).toBe(false);
  });

  it('rejects a missing or different value and clears the stored one', () => {
    const state = authService.beginOAuthState();
    expect(authService.consumeOAuthState('f'.repeat(64))).toBe(false);
    expect(authService.consumeOAuthState(state)).toBe(false);
    authService.beginOAuthState();
    expect(authService.consumeOAuthState(null)).toBe(false);
  });

  it('rejects any value when this tab never started a login', () => {
    expect(authService.consumeOAuthState('anything')).toBe(false);
  });

  it('two logins produce different state values', () => {
    expect(authService.beginOAuthState()).not.toBe(authService.beginOAuthState());
  });
});

describe('authService.storeOAuthCallbackSession', () => {
  beforeEach(() => window.localStorage.clear());

  it('drops an earlier refresh token when the callback carries none', () => {
    window.localStorage.setItem('novacron_refresh_token', 'previous-account-refresh');
    authService.storeOAuthCallbackSession({
      token: 'header.e30.sig',
      user: { id: 'u1', email: 'a@example.com' } as UserResponse,
      memberships: admitted,
      session: { id: 's1', expiresAt: new Date(Date.now() + 60_000).toISOString() } as SessionResponse,
    });
    expect(window.localStorage.getItem('novacron_refresh_token')).toBeNull();
    expect(window.localStorage.getItem('novacron_token')).toBe('header.e30.sig');
  });
});
