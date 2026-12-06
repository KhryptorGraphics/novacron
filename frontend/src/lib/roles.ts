import { authService, type UserResponse } from '@/lib/auth';

// Role checks only decide which controls are shown; every permission is
// enforced by the server routes. The server's roles: viewer | operator |
// admin | super-admin | readonly | user.

type RoleCarrier = Pick<UserResponse, 'role' | 'roles'> | null | undefined;

function rolesOf(user: RoleCarrier): string[] {
  return [user?.role, ...(user?.roles ?? [])].filter((r): r is string => typeof r === 'string');
}

/** admin or super-admin. Defaults to the signed-in user. */
export function isAdminRole(user: RoleCarrier = authService.getCurrentUser()): boolean {
  return rolesOf(user).some((r) => r === 'admin' || r === 'super-admin');
}

/** operator or above: may mutate VMs, transfers and interfaces. */
export function isOperatorRole(user: RoleCarrier = authService.getCurrentUser()): boolean {
  return rolesOf(user).some((r) => r === 'operator' || r === 'admin' || r === 'super-admin');
}
