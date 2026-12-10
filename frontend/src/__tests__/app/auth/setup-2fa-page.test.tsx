import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import Setup2FAPage from '@/app/auth/setup-2fa/page';
import { authService } from '@/lib/auth';

const mockPush = jest.fn();

// Stable across renders, like the real App Router object: the setup page's
// mount effect lists the router in its dependencies.
const mockRouter = { push: mockPush };

jest.mock('next/navigation', () => ({
  useRouter: () => mockRouter,
}));

jest.mock('@/components/ui/use-toast', () => {
  const toast = jest.fn();
  return { useToast: () => ({ toast }) };
});

jest.mock('@/lib/auth', () => ({
  authService: {
    isAuthenticated: jest.fn(),
    getCurrentUser: jest.fn(),
    get2FAStatus: jest.fn(),
    setup2FA: jest.fn(),
    get2FAQRCode: jest.fn(),
    verify2FASetup: jest.fn(),
    enable2FA: jest.fn(),
  },
}));

const setupResponse = {
  secret: 'JBSWY3DPEHPK3PXP',
  qr_code_url: 'otpauth://totp/NovaCron:admin',
  backup_codes: ['CODE-1', 'CODE-2'],
  manual_entry_key: 'MANUAL-KEY',
};

describe('Setup2FAPage', () => {
  beforeAll(() => {
    Object.defineProperty(URL, 'createObjectURL', {
      writable: true,
      value: jest.fn(() => 'blob:qr'),
    });
    Object.defineProperty(URL, 'revokeObjectURL', {
      writable: true,
      value: jest.fn(),
    });
  });

  beforeEach(() => {
    jest.clearAllMocks();
    (authService.isAuthenticated as jest.Mock).mockReturnValue(true);
    (authService.getCurrentUser as jest.Mock).mockReturnValue({
      id: 'user-7',
      email: 'admin@novacron.io',
    });
    (authService.get2FAQRCode as jest.Mock).mockResolvedValue(
      new Blob(['qr'], { type: 'image/png' }),
    );
    (authService.setup2FA as jest.Mock).mockResolvedValue(setupResponse);
  });

  it('asks for the current factor instead of calling setup when 2FA is already enabled', async () => {
    (authService.get2FAStatus as jest.Mock).mockResolvedValue({
      enabled: true,
      backup_codes_remaining: 4,
      setup: true,
    });

    render(<Setup2FAPage />);

    expect(await screen.findByText('Confirm Your Current 2FA')).toBeInTheDocument();
    expect(authService.setup2FA).not.toHaveBeenCalled();
    expect(authService.get2FAQRCode).not.toHaveBeenCalled();
    expect(screen.getByLabelText('Password')).toBeInTheDocument();
    expect(screen.getByLabelText('Authenticator code')).toBeInTheDocument();
    expect(screen.getByLabelText('Use a backup code instead')).toBeInTheDocument();
  });

  it('starts a first setup without step-up proof', async () => {
    (authService.get2FAStatus as jest.Mock).mockResolvedValue({
      enabled: false,
      backup_codes_remaining: 0,
      setup: false,
    });

    render(<Setup2FAPage />);

    await waitFor(() => expect(authService.setup2FA).toHaveBeenCalledWith(undefined));
    expect(await screen.findByText('MANUAL-KEY')).toBeInTheDocument();
    expect(screen.getByText('CODE-1')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /continue to verification/i })).toBeInTheDocument();
  });

  it('sends password and TOTP code as step-up proof, then shows the replacement secret', async () => {
    (authService.get2FAStatus as jest.Mock).mockResolvedValue({
      enabled: true,
      backup_codes_remaining: 4,
      setup: true,
    });
    const user = userEvent.setup();

    render(<Setup2FAPage />);
    await screen.findByText('Confirm Your Current 2FA');
    await user.type(screen.getByLabelText('Password'), 'Password123!');
    await user.type(screen.getByLabelText('Authenticator code'), '123456');
    await user.click(screen.getByRole('button', { name: /replace 2fa secret/i }));

    await waitFor(() =>
      expect(authService.setup2FA).toHaveBeenCalledWith({
        password: 'Password123!',
        code: '123456',
        isBackupCode: false,
      }),
    );
    expect(await screen.findByText('MANUAL-KEY')).toBeInTheDocument();
    expect(screen.getByText(/previous 2FA secret and backup codes are no longer valid/i)).toBeInTheDocument();
  });

  it('sends a backup code when that option is chosen', async () => {
    (authService.get2FAStatus as jest.Mock).mockResolvedValue({
      enabled: true,
      backup_codes_remaining: 4,
      setup: true,
    });
    const user = userEvent.setup();

    render(<Setup2FAPage />);
    await screen.findByText('Confirm Your Current 2FA');
    await user.type(screen.getByLabelText('Password'), 'Password123!');
    await user.click(screen.getByLabelText('Use a backup code instead'));
    expect(screen.getByLabelText('Backup code')).toBeInTheDocument();
    await user.type(screen.getByLabelText('Backup code'), ' ABCD-EFGH ');
    await user.click(screen.getByRole('button', { name: /replace 2fa secret/i }));

    await waitFor(() =>
      expect(authService.setup2FA).toHaveBeenCalledWith({
        password: 'Password123!',
        code: 'ABCD-EFGH',
        isBackupCode: true,
      }),
    );
  });

  it('surfaces a refused step-up (403) in the form', async () => {
    (authService.get2FAStatus as jest.Mock).mockResolvedValue({
      enabled: true,
      backup_codes_remaining: 4,
      setup: true,
    });
    (authService.setup2FA as jest.Mock).mockRejectedValue(
      new Error('invalid password or 2FA code'),
    );
    const user = userEvent.setup();

    render(<Setup2FAPage />);
    await screen.findByText('Confirm Your Current 2FA');
    await user.type(screen.getByLabelText('Password'), 'wrong');
    await user.type(screen.getByLabelText('Authenticator code'), '000000');
    await user.click(screen.getByRole('button', { name: /replace 2fa secret/i }));

    expect(await screen.findByRole('alert')).toHaveTextContent('invalid password or 2FA code');
    expect(screen.queryByText('MANUAL-KEY')).not.toBeInTheDocument();
  });

  it('surfaces a rate-limited step-up (429) in the form', async () => {
    (authService.get2FAStatus as jest.Mock).mockResolvedValue({
      enabled: true,
      backup_codes_remaining: 4,
      setup: true,
    });
    (authService.setup2FA as jest.Mock).mockRejectedValue(
      new Error('too many failed 2FA attempts'),
    );
    const user = userEvent.setup();

    render(<Setup2FAPage />);
    await screen.findByText('Confirm Your Current 2FA');
    await user.type(screen.getByLabelText('Password'), 'Password123!');
    await user.type(screen.getByLabelText('Authenticator code'), '123456');
    await user.click(screen.getByRole('button', { name: /replace 2fa secret/i }));

    expect(await screen.findByRole('alert')).toHaveTextContent('too many failed 2FA attempts');
  });
});
