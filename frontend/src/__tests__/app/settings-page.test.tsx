import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import SettingsPage from '@/app/settings/page';
import { authService } from '@/lib/auth';

jest.mock('@/components/auth/AuthGuard', () => ({
  __esModule: true,
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

jest.mock('@/components/auth/TwoFactorSettings', () => ({
  __esModule: true,
  default: () => <div data-testid="two-factor-settings">two-factor-settings</div>,
}));

jest.mock('@/hooks/useAuth', () => ({
  useAuth: () => ({
    user: {
      email: 'admin@novacron.test',
      firstName: 'Nova',
      lastName: 'Admin',
      tenantId: 'default',
      role: 'admin',
      roles: ['admin'],
    },
  }),
}));

jest.mock('@/lib/auth', () => ({
  authService: {
    listSessions: jest.fn(),
    revokeSession: jest.fn(),
    revokeOtherSessions: jest.fn(),
  },
}));

const current = {
  id: '11111111-aaaa-4bbb-8ccc-000000000001',
  createdAt: '2026-12-01T10:00:00Z',
  lastAccessedAt: '2026-12-02T11:00:00Z',
  expiresAt: '2026-12-09T10:00:00Z',
  ipAddress: '192.0.2.10',
  userAgent: 'Mozilla/5.0 (X11; Linux x86_64; rv:140.0) Gecko/20100101 Firefox/140.0',
  current: true,
};
const other = {
  id: '22222222-bbbb-4ccc-8ddd-000000000002',
  createdAt: '2026-11-20T08:00:00Z',
  lastAccessedAt: '2026-11-21T09:00:00Z',
  expiresAt: '2026-11-28T08:00:00Z',
  ipAddress: '198.51.100.7',
  userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 Version/18.0 Mobile Safari/604.1',
  current: false,
};
const sessions = [current, other];

describe('SettingsPage', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    (authService.listSessions as jest.Mock).mockResolvedValue(sessions);
    (authService.revokeSession as jest.Mock).mockResolvedValue({ success: true });
    (authService.revokeOtherSessions as jest.Mock).mockResolvedValue({ revoked: 1 });
  });

  it('renders the account and security scoped settings surface', async () => {
    render(<SettingsPage />);

    expect(screen.getByText('Settings')).toBeInTheDocument();
    expect(screen.getByText(/Account and security preferences only/i)).toBeInTheDocument();
    expect(screen.getByTestId('two-factor-settings')).toBeInTheDocument();
    expect(await screen.findByText('Firefox on Linux')).toBeInTheDocument();
  });

  it('lists device and address, marking the current session, which has no revoke button', async () => {
    render(<SettingsPage />);

    const own = await screen.findByRole('row', { name: /192\.0\.2\.10/ });
    expect(within(own).getByText('Firefox on Linux')).toBeInTheDocument();
    expect(within(own).getByText('This session')).toBeInTheDocument();
    expect(within(own).queryByRole('button')).toBeNull();

    const phone = screen.getByRole('row', { name: /198\.51\.100\.7/ });
    expect(within(phone).getByText('Safari on iOS')).toBeInTheDocument();
    expect(within(phone).getByRole('button', { name: /revoke session on safari on ios/i })).toBeInTheDocument();
  });

  it('revokes a session only after confirmation, then reloads the list', async () => {
    const user = userEvent.setup();
    render(<SettingsPage />);

    await user.click(await screen.findByRole('button', { name: /revoke session on safari/i }));
    await user.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(authService.revokeSession).not.toHaveBeenCalled();

    (authService.listSessions as jest.Mock).mockResolvedValue([current]);
    await user.click(screen.getByRole('button', { name: /revoke session on safari/i }));
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Revoke session' }));

    await waitFor(() => expect(authService.revokeSession).toHaveBeenCalledWith(other.id));
    await waitFor(() => expect(screen.queryByText('198.51.100.7')).toBeNull());
    expect(screen.queryByRole('button', { name: /sign out all other sessions/i })).toBeNull();
  });

  it('signs out every other session after confirmation', async () => {
    const user = userEvent.setup();
    render(<SettingsPage />);

    await user.click(await screen.findByRole('button', { name: /sign out all other sessions/i }));
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Sign out others' }));

    await waitFor(() => expect(authService.revokeOtherSessions).toHaveBeenCalledTimes(1));
    expect(authService.revokeSession).not.toHaveBeenCalled();
    await waitFor(() => expect(authService.listSessions).toHaveBeenCalledTimes(2));
  });

  it('reports a failed revoke with the server message', async () => {
    (authService.revokeSession as jest.Mock).mockRejectedValue(new Error('session not found'));
    const user = userEvent.setup();
    render(<SettingsPage />);

    await user.click(await screen.findByRole('button', { name: /revoke session on safari/i }));
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Revoke session' }));

    expect(await screen.findByText('session not found')).toBeInTheDocument();
  });

  it('surfaces the server message when sessions cannot be loaded and retries', async () => {
    (authService.listSessions as jest.Mock)
      .mockRejectedValueOnce(new Error('failed to list sessions'))
      .mockResolvedValueOnce(sessions);
    const user = userEvent.setup();
    render(<SettingsPage />);

    expect(await screen.findByText('failed to list sessions')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /retry/i }));
    expect(await screen.findByText('192.0.2.10')).toBeInTheDocument();
    expect(authService.listSessions).toHaveBeenCalledTimes(2);
  });
});
