import { render, screen } from '@testing-library/react';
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
    getSession: jest.fn(),
  },
}));

const sessions = [
  {
    id: '11111111-aaaa-4bbb-8ccc-000000000001',
    createdAt: '2026-12-01T10:00:00Z',
    lastAccessedAt: '2026-12-02T11:00:00Z',
    expiresAt: '2026-12-09T10:00:00Z',
  },
  {
    id: '22222222-bbbb-4ccc-8ddd-000000000002',
    createdAt: '2026-11-20T08:00:00Z',
    lastAccessedAt: '2026-11-21T09:00:00Z',
    expiresAt: '2026-11-28T08:00:00Z',
  },
];

describe('SettingsPage', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    (authService.listSessions as jest.Mock).mockResolvedValue(sessions);
    (authService.getSession as jest.Mock).mockReturnValue({
      id: '11111111-aaaa-4bbb-8ccc-000000000001',
    });
  });

  it('renders the account and security scoped settings surface', async () => {
    render(<SettingsPage />);

    expect(screen.getByText('Settings')).toBeInTheDocument();
    expect(screen.getByText(/Account and security preferences only/i)).toBeInTheDocument();
    expect(screen.getByTestId('two-factor-settings')).toBeInTheDocument();
    expect(await screen.findByText('11111111')).toBeInTheDocument();
  });

  it('lists the caller sessions with the current one marked', async () => {
    render(<SettingsPage />);

    expect(await screen.findByText('11111111')).toBeInTheDocument();
    expect(screen.getByText('22222222')).toBeInTheDocument();
    expect(screen.getByText('This session')).toBeInTheDocument();
    expect(authService.listSessions).toHaveBeenCalledTimes(1);
    expect(
      screen.getByText(/no device name or IP address for a session/i),
    ).toBeInTheDocument();
    expect(screen.getByText(/no per-session/i)).toBeInTheDocument();
  });

  it('surfaces the server message when sessions cannot be loaded and retries', async () => {
    (authService.listSessions as jest.Mock)
      .mockRejectedValueOnce(new Error('failed to list sessions'))
      .mockResolvedValueOnce(sessions);
    const user = userEvent.setup();
    render(<SettingsPage />);

    expect(await screen.findByText('failed to list sessions')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /retry/i }));
    expect(await screen.findByText('11111111')).toBeInTheDocument();
    expect(authService.listSessions).toHaveBeenCalledTimes(2);
  });
});
