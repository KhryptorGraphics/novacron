import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import ClusterSelectionPage from '@/app/clusters/select/page';
import { authService } from '@/lib/auth';

const mockPush = jest.fn();
const mockSelectCluster = jest.fn();

// Stable across renders, like the real App Router object: the setup page's
// mount effect lists the router in its dependencies.
const mockRouter = { push: mockPush };

jest.mock('next/navigation', () => ({
  useRouter: () => mockRouter,
}));

jest.mock('@/components/auth/AuthGuard', () => ({
  __esModule: true,
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

jest.mock('@/components/ui/use-toast', () => {
  const toast = jest.fn();
  return { useToast: () => ({ toast }) };
});

const embeddedMemberships: unknown[] = [];
let mockMemberships: unknown[] = embeddedMemberships;

jest.mock('@/hooks/useAuth', () => ({
  useAuth: () => ({
    memberships: mockMemberships,
    selectedCluster: null,
    selectCluster: mockSelectCluster,
  }),
}));

jest.mock('@/lib/auth', () => ({
  authService: {
    listAdmissions: jest.fn(),
  },
}));

const admission = {
  admitted: true,
  state: 'active',
  clusterId: 'fab-a',
  cluster: {
    id: 'fab-a',
    name: 'Fabric A',
    currentNodeCount: 2,
    tier: 'standard',
  },
};

describe('ClusterSelectionPage', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockMemberships = embeddedMemberships;
  });

  it('refreshes admissions from the canonical route on mount', async () => {
    (authService.listAdmissions as jest.Mock).mockResolvedValue([admission]);

    render(<ClusterSelectionPage />);

    expect(await screen.findByText('Fabric A')).toBeInTheDocument();
    expect(authService.listAdmissions).toHaveBeenCalledTimes(1);
    expect(screen.queryByText('Admissions could not be refreshed')).not.toBeInTheDocument();
  });

  it('keeps the embedded admissions and explains a refresh failure', async () => {
    mockMemberships = [admission];
    (authService.listAdmissions as jest.Mock).mockRejectedValue(new Error('user not found'));

    render(<ClusterSelectionPage />);

    expect(await screen.findByText('Admissions could not be refreshed')).toBeInTheDocument();
    expect(screen.getByText(/user not found/)).toBeInTheDocument();
    expect(screen.getByText('Fabric A')).toBeInTheDocument();
  });

  it('states honestly when the server reports no active admissions', async () => {
    (authService.listAdmissions as jest.Mock).mockResolvedValue([
      { admitted: false, state: 'pending', clusterId: 'fab-a' },
    ]);

    render(<ClusterSelectionPage />);

    expect(
      await screen.findByText(/no active cluster admissions for this account/i),
    ).toBeInTheDocument();
  });

  it('selects a cluster through the existing flow', async () => {
    (authService.listAdmissions as jest.Mock).mockResolvedValue([admission]);
    mockSelectCluster.mockResolvedValue('/dashboard');
    const user = userEvent.setup();

    render(<ClusterSelectionPage />);
    await user.click(await screen.findByRole('button', { name: /use this cluster/i }));

    await waitFor(() => expect(mockSelectCluster).toHaveBeenCalledWith('fab-a'));
    expect(mockPush).toHaveBeenCalledWith('/dashboard');
  });
});
