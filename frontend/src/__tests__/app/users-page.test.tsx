import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import UsersPage from '@/app/users/page';
import { adminApi } from '@/lib/api/admin';

jest.mock('@/components/auth/AuthGuard', () => ({
  __esModule: true,
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

// One stable toast function, like the real module: a new jest.fn() per
// render would re-run every effect that lists toast as a dependency.
jest.mock('@/components/ui/use-toast', () => {
  const toast = jest.fn();
  return { useToast: () => ({ toast }) };
});

jest.mock('@/hooks/useAuth', () => ({
  useAuth: () => ({
    user: {
      role: 'admin',
      roles: ['admin'],
    },
  }),
}));

jest.mock('@/lib/api/security', () => ({
  securityAPI: {
    getRoles: jest.fn().mockResolvedValue([
      { id: 'auditor', name: 'Auditor', description: '', permissions: [] },
      { id: 'viewer', name: 'Viewer', description: '', permissions: [] },
    ]),
  },
}));

const alice = {
  id: '7f9c1b9e-0000-4000-8000-000000000001',
  username: 'alice',
  email: 'alice@novacron.test',
  role: 'admin',
  status: 'active',
  created_at: '2026-04-18T00:00:00Z',
  updated_at: '2026-04-18T00:00:00Z',
};

jest.mock('@/lib/api/admin', () => ({
  adminApi: {
    users: {
      list: jest.fn(),
      create: jest.fn(),
      update: jest.fn(),
      delete: jest.fn(),
      assignRoles: jest.fn(),
    },
  },
}));

const users = adminApi.users as jest.Mocked<typeof adminApi.users>;

beforeEach(() => {
  jest.clearAllMocks();
  users.list.mockResolvedValue({ users: [alice], total: 250, page: 1, page_size: 100, total_pages: 3 });
  users.create.mockResolvedValue({ ...alice, id: '2', username: 'bob', role: 'viewer' });
});

describe('UsersPage', () => {
  it('renders the canonical admin user inventory with the full total and pages', async () => {
    const user = userEvent.setup();
    render(<UsersPage />);

    expect(screen.getByText('Users')).toBeInTheDocument();
    expect(screen.getByText(/admin-only user management/i)).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText('alice')).toBeInTheDocument();
      expect(screen.getByText('alice@novacron.test')).toBeInTheDocument();
    });
    // Every matching user counts, not only the 100 on this page.
    expect(screen.getByText('250')).toBeInTheDocument();
    expect(screen.getByText('Active (this page)')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Next' }));
    await waitFor(() => expect(users.list).toHaveBeenLastCalledWith(expect.objectContaining({ page: 2 })));
  });

  it('creates a viewer by default with a single write', async () => {
    const user = userEvent.setup();
    render(<UsersPage />);
    await screen.findByText('alice');

    await user.click(screen.getByRole('button', { name: 'Add User' }));
    await user.type(screen.getByLabelText('Username'), 'bob');
    await user.type(screen.getByLabelText('Email'), 'bob@novacron.test');
    await user.type(screen.getByLabelText('Password'), 'StrongPass123!');
    await user.click(screen.getByRole('button', { name: 'Create User' }));

    await waitFor(() => expect(users.create).toHaveBeenCalledWith(expect.objectContaining({ role: 'viewer' })));
    expect(users.assignRoles).not.toHaveBeenCalled();
    expect(await screen.findByText('251')).toBeInTheDocument();
  });
});
