import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import TwoFactorSettings from '@/components/auth/TwoFactorSettings';
import { authService } from '@/lib/auth';

jest.mock('@/lib/auth', () => ({
  authService: {
    get2FAStatus: jest.fn(),
    disable2FA: jest.fn(),
    generateBackupCodes: jest.fn(),
  },
}));

// One stable toast function, like the real module: a new jest.fn() per
// render would re-run every effect that lists toast as a dependency.
jest.mock('@/components/ui/use-toast', () => {
  const toast = jest.fn();
  return { useToast: () => ({ toast }) };
});

describe('TwoFactorSettings step-up', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    (authService.get2FAStatus as jest.Mock).mockResolvedValue({ enabled: true, backup_codes_remaining: 4 });
  });

  it('shows the remaining backup-code count from the status route', async () => {
    render(<TwoFactorSettings />);
    expect(await screen.findByText('4 backup codes remaining')).toBeInTheDocument();
  });

  it('renders a pending setup honestly instead of claiming 2FA is active', async () => {
    (authService.get2FAStatus as jest.Mock).mockResolvedValue({
      enabled: false,
      backup_codes_remaining: 0,
      setup: true,
    });
    render(<TwoFactorSettings />);

    expect(await screen.findByText('Setup incomplete')).toBeInTheDocument();
    expect(screen.getByText(/no code from it has been verified/i)).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /finish 2fa setup/i })).toHaveAttribute(
      'href',
      '/auth/setup-2fa',
    );
    expect(screen.queryByText('Enabled')).not.toBeInTheDocument();
  });

  it('asks for password and code before disabling and sends both', async () => {
    (authService.disable2FA as jest.Mock).mockResolvedValue({ success: true, message: 'disabled' });
    const user = userEvent.setup();
    render(<TwoFactorSettings />);

    await user.click(await screen.findByRole('button', { name: /disable 2fa/i }));
    const disableButtons = screen.getAllByRole('button', { name: /disable 2fa/i });
    const submit = disableButtons[disableButtons.length - 1];
    expect(submit).toBeDisabled();
    await user.type(screen.getByLabelText('Password'), 'Password123!');
    await user.type(screen.getByLabelText('Authenticator code'), '123456');
    await user.click(submit);

    await waitFor(() =>
      expect(authService.disable2FA).toHaveBeenCalledWith({ password: 'Password123!', code: '123456', isBackupCode: false }),
    );
  });

  it('keeps the dialog open with the server message when the step-up is refused', async () => {
    (authService.generateBackupCodes as jest.Mock).mockRejectedValue(new Error('invalid password or code'));
    const user = userEvent.setup();
    render(<TwoFactorSettings />);

    await user.click(await screen.findByRole('button', { name: /new backup codes/i }));
    await user.type(screen.getByLabelText('Password'), 'wrong');
    await user.click(screen.getByLabelText('Use a backup code instead'));
    await user.type(screen.getByLabelText('Backup code'), 'AAAA-BBBB');
    await user.click(screen.getByRole('button', { name: 'Generate codes' }));

    expect(await screen.findByRole('alert')).toHaveTextContent('invalid password or code');
    expect(authService.generateBackupCodes).toHaveBeenCalledWith({ password: 'wrong', code: 'AAAA-BBBB', isBackupCode: true });
  });
});
