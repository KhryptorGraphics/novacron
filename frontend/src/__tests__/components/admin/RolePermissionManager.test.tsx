import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe, toHaveNoViolations } from 'jest-axe';

import RolePermissionManager from '@/components/admin/RolePermissionManager';
import { ROLE_PERMISSIONS_NOTE, securityAPI } from '@/lib/api/security';

expect.extend(toHaveNoViolations);

jest.mock('@/lib/api/security', () => ({
  ...jest.requireActual('@/lib/api/security'),
  securityAPI: {
    getRoles: jest.fn(),
    getPermissions: jest.fn(),
    getUserRoleAssignments: jest.fn(),
    assignUserRoles: jest.fn(),
  },
}));

jest.mock('@/components/ui/use-toast', () => {
  const toast = jest.fn();
  return { useToast: () => ({ toast }) };
});

beforeAll(() => {
  // Radix RadioGroup measures its items; jsdom has no ResizeObserver.
  global.ResizeObserver = class {
    observe = jest.fn();
    unobserve = jest.fn();
    disconnect = jest.fn();
  } as unknown as typeof ResizeObserver;
});

const api = securityAPI as jest.Mocked<typeof securityAPI>;

beforeEach(() => {
  jest.clearAllMocks();
  api.getRoles.mockResolvedValue([
    { id: 'auditor', name: 'Auditor', description: 'Custom', permissions: ['audit.read'] },
    { id: 'super-admin', name: 'Super Admin', description: 'Everything', permissions: ['*'] },
    { id: 'viewer', name: 'Viewer', description: 'Read', permissions: ['security.read'] },
  ]);
  api.getPermissions.mockResolvedValue([
    { id: 'audit.read', name: 'Audit Read', description: '' },
    { id: 'security.read', name: 'Security Read', description: '' },
  ]);
  api.getUserRoleAssignments.mockResolvedValue(['viewer']);
  api.assignUserRoles.mockImplementation(async (_user, roles) => roles);
});

describe('RolePermissionManager', () => {
  it('selects one role at a time and saves exactly that role', async () => {
    const user = userEvent.setup();
    const { container } = render(<RolePermissionManager />);

    await user.type(screen.getByLabelText('User ID'), 'user-1');
    await screen.findByRole('radio', { name: /Viewer/ });
    await user.click(screen.getByRole('button', { name: 'Load Assignments' }));
    await waitFor(() => expect(screen.getByRole('radio', { name: /Viewer/ })).toBeChecked());

    await user.click(screen.getByRole('radio', { name: /Auditor/ }));
    expect(screen.getByRole('radio', { name: /Auditor/ })).toBeChecked();
    expect(screen.getByRole('radio', { name: /Viewer/ })).not.toBeChecked();
    expect(screen.queryByRole('checkbox')).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Save Assignments' }));
    expect(api.assignUserRoles).toHaveBeenCalledWith('user-1', ['auditor']);
    expect(screen.getByText(ROLE_PERMISSIONS_NOTE)).toBeInTheDocument();
    expect(await axe(container, { rules: { 'heading-order': { enabled: false } } })).toHaveNoViolations();
  });

  it("lists every permission for a role that grants '*'", async () => {
    const user = userEvent.setup();
    render(<RolePermissionManager />);

    await user.click(await screen.findByRole('radio', { name: /Super Admin/ }));

    expect(screen.getByText('Audit Read')).toBeInTheDocument();
    expect(screen.getByText('Security Read')).toBeInTheDocument();
  });
});
