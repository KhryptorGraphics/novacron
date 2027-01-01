import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { RegistrationWizard } from '@/components/auth/RegistrationWizard';
import { authService } from '@/lib/auth';

// The component calls @/lib/auth's authService (not @/lib/api's apiService).
jest.mock('@/lib/auth', () => ({
  authService: {
    checkEmailAvailability: jest.fn(),
    register: jest.fn(),
  },
}));

// Mock router
const mockPush = jest.fn();
jest.mock('next/navigation', () => ({
  useRouter: () => ({
    push: mockPush,
  }),
}));

// Mock framer-motion
jest.mock('framer-motion', () => {
  // eslint-disable-next-line @typescript-eslint/no-require-imports -- require inside a jest.mock factory cannot be a top-level import
  const React = require('react');
  // Stable passthrough component per motion.<tag> (div, li, span, ...) so list
  // animations don't render `undefined`, and refs stay stable across renders
  // (a fresh function each access would remount subtrees and drop fields).
  const cache: Record<string, any> = {};
  return {
    motion: new Proxy(
      {},
      {
        get: (_target, tag: string | symbol) => {
          if (typeof tag !== 'string') return undefined;
          if (!cache[tag]) {
            cache[tag] = ({ children, ...props }: any) =>
              React.createElement(tag, props, children);
          }
          return cache[tag];
        },
      }
    ),
    AnimatePresence: ({ children }: any) => children,
  };
});

describe('RegistrationWizard', () => {
  const mockOnComplete = jest.fn();
  const user = userEvent.setup();

  beforeEach(() => {
    jest.clearAllMocks();
    (authService.checkEmailAvailability as jest.Mock).mockResolvedValue({ available: true });
    (authService.register as jest.Mock).mockResolvedValue({ success: true });
  });

  it('renders initial step with account type selection', () => {
    render(<RegistrationWizard onComplete={mockOnComplete} />);
    
    expect(screen.getByText('Create Your NovaCron Account')).toBeInTheDocument();
    expect(screen.getByText('Step 1 of 3: Choose your account type')).toBeInTheDocument();
    expect(screen.getByText('Personal Account')).toBeInTheDocument();
    expect(screen.getByText('Organization Account')).toBeInTheDocument();
  });

  it('progresses through personal account registration flow', async () => {
    render(<RegistrationWizard onComplete={mockOnComplete} />);
    
    // Step 1: Select personal account
    const personalRadio = screen.getByLabelText('Personal Account');
    await user.click(personalRadio);
    
    const nextButton = screen.getByRole('button', { name: /next/i });
    await user.click(nextButton);

    // Step 2: Personal information
    await waitFor(() => {
      expect(screen.getByText(/Step 2 of 3/)).toBeInTheDocument();
    });

    // Fill out personal information
    await user.type(screen.getByLabelText('First Name *'), 'John');
    await user.type(screen.getByLabelText('Last Name *'), 'Doe');
    await user.type(screen.getByLabelText('Email Address *'), 'john.doe@test.local');

    await user.click(nextButton);

    // Step 3: Security
    await waitFor(() => {
      expect(screen.getByText(/Step 3 of 3/)).toBeInTheDocument();
    });

    // Fill out password
    await user.type(screen.getByLabelText('Password *'), 'SecurePassword123!');
    await user.type(screen.getByLabelText('Confirm Password *'), 'SecurePassword123!');

    // Complete registration
    const completeButton = screen.getByRole('button', { name: /complete registration/i });
    await user.click(completeButton);

    // onComplete is provided, so the component invokes it (not authService.register).
    await waitFor(() => {
      expect(mockOnComplete).toHaveBeenCalledWith(
        expect.objectContaining({
          firstName: 'John',
          lastName: 'Doe',
          email: 'john.doe@test.local',
          password: 'SecurePassword123!',
          accountType: 'personal',
        })
      );
    });
  });

  it('shows organization step for organization account', async () => {
    render(<RegistrationWizard onComplete={mockOnComplete} />);
    
    // Select organization account
    const orgRadio = screen.getByLabelText('Organization Account');
    await user.click(orgRadio);

    expect(screen.getByText(/Step 1 of 4/)).toBeInTheDocument();
    
    const nextButton = screen.getByRole('button', { name: /next/i });
    await user.click(nextButton);

    // Fill personal info
    await user.type(screen.getByLabelText('First Name *'), 'Jane');
    await user.type(screen.getByLabelText('Last Name *'), 'Smith');
    await user.type(screen.getByLabelText('Email Address *'), 'jane@company.com');

    await user.click(nextButton);

    // Should show organization step
    await waitFor(() => {
      expect(screen.getByText(/Step 3 of 4/)).toBeInTheDocument();
      expect(screen.getByLabelText('Organization Name *')).toBeInTheDocument();
    });
  });

  it('validates required fields', async () => {
    render(<RegistrationWizard onComplete={mockOnComplete} />);
    
    const nextButton = screen.getByRole('button', { name: /next/i });
    await user.click(nextButton);

    await waitFor(() => {
      expect(screen.getByText('Please select an account type')).toBeInTheDocument();
    });
  });

  it('validates email availability', async () => {
    (authService.checkEmailAvailability as jest.Mock).mockResolvedValue({ available: false });
    
    render(<RegistrationWizard onComplete={mockOnComplete} />);
    
    // Select personal account and go to next step
    const personalRadio = screen.getByLabelText('Personal Account');
    await user.click(personalRadio);
    await user.click(screen.getByRole('button', { name: /next/i }));

    // Type email that's not available
    const emailInput = screen.getByLabelText('Email Address *');
    await user.type(emailInput, 'taken@test.local');

    await waitFor(() => {
      expect(screen.getByText('This email is already registered')).toBeInTheDocument();
    });

    // checkEmailAvailability is debounced, so wait for the trailing call.
    await waitFor(() => {
      expect(authService.checkEmailAvailability).toHaveBeenCalledWith('taken@test.local');
    }, { timeout: 3000 });
  });

  it('validates password strength', async () => {
    render(<RegistrationWizard onComplete={mockOnComplete} />);
    
    // Navigate to security step
    await user.click(screen.getByLabelText('Personal Account'));
    await user.click(screen.getByRole('button', { name: /next/i }));
    
    await user.type(screen.getByLabelText('First Name *'), 'John');
    await user.type(screen.getByLabelText('Last Name *'), 'Doe');
    await user.type(screen.getByLabelText('Email Address *'), 'john@test.local');
    await user.click(screen.getByRole('button', { name: /next/i }));

    // Type weak password
    await user.type(screen.getByLabelText('Password *'), '123');

    await waitFor(() => {
      expect(screen.getByText('Very Weak')).toBeInTheDocument();
    });
  });

  it('shows password mismatch error', async () => {
    render(<RegistrationWizard onComplete={mockOnComplete} />);
    
    // Navigate to security step
    await user.click(screen.getByLabelText('Personal Account'));
    await user.click(screen.getByRole('button', { name: /next/i }));
    
    await user.type(screen.getByLabelText('First Name *'), 'John');
    await user.type(screen.getByLabelText('Last Name *'), 'Doe');
    await user.type(screen.getByLabelText('Email Address *'), 'john@test.local');
    await user.click(screen.getByRole('button', { name: /next/i }));

    // Type mismatched passwords
    await user.type(screen.getByLabelText('Password *'), 'Password123!');
    await user.type(screen.getByLabelText('Confirm Password *'), 'Different123!');

    await waitFor(() => {
      expect(screen.getByText('Passwords do not match')).toBeInTheDocument();
    });
  });

  it('handles registration errors gracefully', async () => {
    mockOnComplete.mockRejectedValueOnce(new Error('Registration failed'));
    
    render(<RegistrationWizard onComplete={mockOnComplete} />);
    
    // Complete the form
    await user.click(screen.getByLabelText('Personal Account'));
    await user.click(screen.getByRole('button', { name: /next/i }));
    
    await user.type(screen.getByLabelText('First Name *'), 'John');
    await user.type(screen.getByLabelText('Last Name *'), 'Doe');
    await user.type(screen.getByLabelText('Email Address *'), 'john@test.local');
    await user.click(screen.getByRole('button', { name: /next/i }));

    await user.type(screen.getByLabelText('Password *'), 'SecurePassword123!');
    await user.type(screen.getByLabelText('Confirm Password *'), 'SecurePassword123!');

    const completeButton = screen.getByRole('button', { name: /complete registration/i });
    await user.click(completeButton);

    // The server's own message is shown, not a generic "try again".
    await waitFor(() => {
      expect(screen.getByText('Registration failed')).toBeInTheDocument();
    });
  });

  it('explains that self-registration is disabled when the server answers 403', async () => {
    mockOnComplete.mockRejectedValueOnce(new Error('registration is disabled'));

    render(<RegistrationWizard onComplete={mockOnComplete} />);

    await user.click(screen.getByLabelText('Personal Account'));
    await user.click(screen.getByRole('button', { name: /next/i }));
    await user.type(screen.getByLabelText('First Name *'), 'John');
    await user.type(screen.getByLabelText('Last Name *'), 'Doe');
    await user.type(screen.getByLabelText('Email Address *'), 'john@test.local');
    await user.click(screen.getByRole('button', { name: /next/i }));
    await user.type(screen.getByLabelText('Password *'), 'SecurePassword123!');
    await user.type(screen.getByLabelText('Confirm Password *'), 'SecurePassword123!');
    await user.click(screen.getByRole('button', { name: /complete registration/i }));

    expect(
      await screen.findByText('Self-registration is disabled on this server. Ask an administrator to create your account.'),
    ).toBeInTheDocument();
  });

  /** Steps through the wizard to the Security step and fills a valid password. */
  async function fillToSecurityStep(accountType: 'Personal Account' | 'Organization Account') {
    await user.click(screen.getByLabelText(accountType));
    await user.click(screen.getByRole('button', { name: /next/i }));
    await user.type(screen.getByLabelText('First Name *'), 'John');
    await user.type(screen.getByLabelText('Last Name *'), 'Doe');
    await user.type(screen.getByLabelText('Email Address *'), 'john@test.local');
    await user.type(screen.getByLabelText('Phone Number (Optional)'), '+1 555 123 4567');
    await user.click(screen.getByRole('button', { name: /next/i }));
    if (accountType === 'Organization Account') {
      await user.type(screen.getByLabelText('Organization Name *'), 'Acme Corp');
      await user.click(screen.getByRole('button', { name: /next/i }));
    }
    await user.type(screen.getByLabelText('Password *'), 'SecurePassword123!');
    await user.type(screen.getByLabelText('Confirm Password *'), 'SecurePassword123!');
  }

  it('sends the phone and organization name, and asks for no terms when there are none', async () => {
    render(<RegistrationWizard />);
    await fillToSecurityStep('Organization Account');

    expect(screen.queryByRole('checkbox', { name: /terms/i })).toBeNull();
    expect(screen.queryByText(/you agree to/i)).toBeNull();
    await user.click(screen.getByRole('button', { name: /complete registration/i }));

    await waitFor(() => expect(authService.register).toHaveBeenCalledWith({
      firstName: 'John',
      lastName: 'Doe',
      email: 'john@test.local',
      password: 'SecurePassword123!',
      phone: '+1 555 123 4567',
      organizationName: 'Acme Corp',
    }));
  });

  describe('with terms configured', () => {
    beforeEach(() => {
      process.env.NEXT_PUBLIC_TERMS_URL = 'https://example.test/terms';
      process.env.NEXT_PUBLIC_PRIVACY_URL = 'https://example.test/privacy';
    });
    afterEach(() => {
      delete process.env.NEXT_PUBLIC_TERMS_URL;
      delete process.env.NEXT_PUBLIC_PRIVACY_URL;
    });

    it('links them and requires acceptance', async () => {
      render(<RegistrationWizard />);
      await fillToSecurityStep('Personal Account');

      expect(screen.getByRole('link', { name: 'Terms of Service' })).toHaveAttribute('href', 'https://example.test/terms');
      expect(screen.getByRole('link', { name: 'Privacy Policy' })).toHaveAttribute('href', 'https://example.test/privacy');
      await user.click(screen.getByRole('button', { name: /complete registration/i }));
      expect(await screen.findByText('You must accept the terms and conditions')).toBeInTheDocument();
      expect(authService.register).not.toHaveBeenCalled();

      await user.click(screen.getByLabelText(/I accept the Terms of Service/));
      await user.click(screen.getByRole('button', { name: /complete registration/i }));
      await waitFor(() => expect(authService.register).toHaveBeenCalledTimes(1));
    });
  });

  it('sends a user who asked for 2FA to sign in and set it up', async () => {
    render(<RegistrationWizard />);
    await fillToSecurityStep('Personal Account');
    await user.click(screen.getByLabelText('Enable Two-Factor Authentication'));
    await user.click(screen.getByRole('button', { name: /complete registration/i }));

    await waitFor(
      () => expect(mockPush).toHaveBeenCalledWith('/auth/login?registered=1&setup2fa=1'),
      { timeout: 4000 },
    );
  }, 15000);

  it('can navigate back through steps', async () => {
    render(<RegistrationWizard onComplete={mockOnComplete} />);
    
    // Go to step 2
    await user.click(screen.getByLabelText('Personal Account'));
    await user.click(screen.getByRole('button', { name: /next/i }));

    expect(screen.getByText(/Step 2 of 3/)).toBeInTheDocument();

    // Go back to step 1
    const backButton = screen.getByRole('button', { name: /back/i });
    await user.click(backButton);

    expect(screen.getByText(/Step 1 of 3/)).toBeInTheDocument();
  });
});