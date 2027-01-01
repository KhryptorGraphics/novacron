import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import LoginPage from '@/app/auth/login/page';
import { authService } from '@/lib/auth';

jest.mock('@/lib/auth', () => ({
  OAUTH_STATE_PARAM: 'oauth_state',
  authService: {
    getServerInfo: jest.fn(),
    getGitHubAuthorizationUrl: jest.fn(),
    beginOAuthState: jest.fn(() => 'a'.repeat(64)),
  },
}));

const mockPush = jest.fn();
jest.mock('next/navigation', () => ({
  useRouter: () => ({
    push: mockPush,
  }),
}));

// One stable toast function, like the real module: a new jest.fn() per
// render would re-run every effect that lists toast as a dependency.
jest.mock('@/components/ui/use-toast', () => {
  const toast = jest.fn();
  return { useToast: () => ({ toast }) };
});

const mockLogin = jest.fn();
jest.mock('@/hooks/useAuth', () => ({
  useAuth: () => ({
    login: mockLogin,
    verify2FA: jest.fn(),
    requires2FA: false,
    tempToken: null,
  }),
}));

describe('LoginPage', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    window.history.replaceState(null, '', '/auth/login');
  });

  async function signIn() {
    (authService.getServerInfo as jest.Mock).mockResolvedValue({ auth: { providers: ['password'] } });
    mockLogin.mockResolvedValue('/dashboard');
    render(<LoginPage />);
    await userEvent.type(screen.getByLabelText('Email'), 'new@test.local');
    await userEvent.type(screen.getByLabelText('Password'), 'SecurePassword123!');
    await userEvent.click(screen.getByRole('button', { name: /sign in/i }));
    await waitFor(() => expect(mockPush).toHaveBeenCalled());
  }

  // Registration with "Enable Two-Factor" checked links here with setup2fa=1.
  it('sends a first sign-in that asked for 2FA to its setup', async () => {
    window.history.replaceState(null, '', '/auth/login?registered=1&setup2fa=1');
    await signIn();
    expect(mockPush).toHaveBeenCalledWith('/auth/setup-2fa');
  });

  it('goes to the usual destination otherwise', async () => {
    window.history.replaceState(null, '', '/auth/login?registered=1');
    await signIn();
    expect(mockPush).toHaveBeenCalledWith('/dashboard');
  });

  it('hides the GitHub button when the backend does not advertise the github provider', async () => {
    (authService.getServerInfo as jest.Mock).mockResolvedValue({
      name: 'NovaCron API',
      version: '1.0.0',
      description: '',
      auth: { providers: ['password'] },
    });

    render(<LoginPage />);

    await waitFor(() => expect(authService.getServerInfo).toHaveBeenCalled());
    expect(screen.getByRole('button', { name: /sign in/i })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /continue with github/i })).toBeNull();
  });

  it('shows the GitHub button when the backend advertises the github provider', async () => {
    (authService.getServerInfo as jest.Mock).mockResolvedValue({
      name: 'NovaCron API',
      version: '1.0.0',
      description: '',
      auth: { providers: ['password', 'github'] },
    });

    render(<LoginPage />);

    expect(await screen.findByRole('button', { name: /continue with github/i })).toBeInTheDocument();
  });

  it('keeps the GitHub button hidden when /api/info is unreachable', async () => {
    (authService.getServerInfo as jest.Mock).mockRejectedValue(new Error('offline'));

    render(<LoginPage />);

    await waitFor(() => expect(authService.getServerInfo).toHaveBeenCalled());
    expect(screen.queryByRole('button', { name: /continue with github/i })).toBeNull();
  });

  it('starts GitHub login with this tab\'s OAuth state inside redirect_to', async () => {
    (authService.getServerInfo as jest.Mock).mockResolvedValue({
      name: 'NovaCron API',
      version: '1.0.0',
      description: '',
      auth: { providers: ['password', 'github'] },
    });
    // A rejection keeps the page from navigating away under jsdom.
    (authService.getGitHubAuthorizationUrl as jest.Mock).mockRejectedValue(new Error('not configured'));

    render(<LoginPage />);
    await userEvent.click(await screen.findByRole('button', { name: /continue with github/i }));

    expect(authService.beginOAuthState).toHaveBeenCalledTimes(1);
    expect(authService.getGitHubAuthorizationUrl).toHaveBeenCalledWith(`/dashboard?oauth_state=${'a'.repeat(64)}`);
  });
});
