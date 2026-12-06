import { render, waitFor } from '@testing-library/react';

import GitHubCallbackPage from '@/app/auth/github/callback/page';
import authService from '@/lib/auth';

const replace = jest.fn();
const toast = jest.fn();

jest.mock('next/navigation', () => ({
  useRouter: () => ({ replace }),
}));

jest.mock('@/components/ui/use-toast', () => ({
  useToast: () => ({ toast }),
}));

const b64 = (value: unknown) =>
  window.btoa(JSON.stringify(value)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');

function setFragment(params: Record<string, string>) {
  window.history.replaceState(null, '', `/auth/github/callback#${new URLSearchParams(params).toString()}`);
}

function sessionFragment(redirectTo: string) {
  return {
    token: 'attacker.e30.sig',
    user: b64({ id: 'u1', email: 'a@example.com', firstName: 'A', lastName: 'B', status: 'active' }),
    session: b64({ id: 's1', expiresAt: new Date(Date.now() + 60_000).toISOString() }),
    memberships: b64([{ admitted: true, state: 'active', clusterId: 'local', selected: true }]),
    redirect_to: redirectTo,
  };
}

describe('GitHubCallbackPage', () => {
  beforeEach(() => {
    replace.mockReset();
    toast.mockReset();
    window.localStorage.clear();
    window.sessionStorage.clear();
  });

  it('rejects a callback this tab never started and stores nothing', async () => {
    window.localStorage.setItem('novacron_refresh_token', 'victim-refresh');
    setFragment(sessionFragment('javascript:alert(document.domain)'));

    render(<GitHubCallbackPage />);

    await waitFor(() => expect(replace).toHaveBeenCalledWith('/auth/login'));
    expect(window.localStorage.getItem('novacron_token')).toBeNull();
    expect(window.localStorage.getItem('novacron_refresh_token')).toBe('victim-refresh');
    expect(toast).toHaveBeenCalledWith(expect.objectContaining({ variant: 'destructive' }));
    expect(window.location.hash).toBe('');
  });

  it('rejects a callback whose state does not match the stored one', async () => {
    authService.beginOAuthState();
    setFragment(sessionFragment(`/vms?oauth_state=${'0'.repeat(64)}`));

    render(<GitHubCallbackPage />);

    await waitFor(() => expect(replace).toHaveBeenCalledWith('/auth/login'));
    expect(window.localStorage.getItem('novacron_token')).toBeNull();
  });

  it('accepts a matching state, strips it, and replaces any older refresh token', async () => {
    window.localStorage.setItem('novacron_refresh_token', 'previous-refresh');
    const state = authService.beginOAuthState();
    setFragment(sessionFragment(`/vms?tab=all&oauth_state=${state}`));

    render(<GitHubCallbackPage />);

    await waitFor(() => expect(replace).toHaveBeenCalledWith('/vms?tab=all'));
    expect(window.localStorage.getItem('novacron_token')).toBe('attacker.e30.sig');
    expect(window.localStorage.getItem('novacron_refresh_token')).toBeNull();
    expect(window.location.hash).toBe('');
  });

  it('never navigates off-origin even with a matching state', async () => {
    const state = authService.beginOAuthState();
    // The state cannot ride in an unsafe redirect_to, so the callback fails closed.
    setFragment(sessionFragment(`https://evil.example/?oauth_state=${state}`));

    render(<GitHubCallbackPage />);

    await waitFor(() => expect(replace).toHaveBeenCalledWith('/auth/login'));
    expect(replace).not.toHaveBeenCalledWith(expect.stringContaining('evil'));
  });
});
