'use client';

import { useMemo, useState } from 'react';
import { AlertTriangle, Loader2, Pencil, Plus, Shield, Trash2, UserCheck } from 'lucide-react';

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Checkbox } from '@/components/ui/checkbox';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { ScrollArea } from '@/components/ui/scroll-area';
import { useToast } from '@/components/ui/use-toast';
import { useRbacCatalog } from '@/hooks/useSecurity';
import { securityAPI, type SecurityRoleDefinition } from '@/lib/api/security';

// Seeded roles back the users.role column and the server's role gates. The
// canonical API allows deleting any role, but deleting one of these would
// strand every user assigned to it, so the editor refuses.
const BUILTIN_ROLE_IDS: Record<string, true> = {
  viewer: true,
  readonly: true,
  user: true,
  operator: true,
  admin: true,
  'super-admin': true,
};

interface RoleFormState {
  id: string;
  name: string;
  description: string;
  permissions: string[];
}

const EMPTY_FORM: RoleFormState = { id: '', name: '', description: '', permissions: [] };

export function RoleEditorPanel() {
  const { toast } = useToast();
  const { roles, permissions, loading, error, refresh } = useRbacCatalog();
  const [formOpen, setFormOpen] = useState(false);
  const [editingRole, setEditingRole] = useState<SecurityRoleDefinition | null>(null);
  const [form, setForm] = useState<RoleFormState>(EMPTY_FORM);
  const [formError, setFormError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState<SecurityRoleDefinition | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [permissionUserId, setPermissionUserId] = useState('');
  const [userPermissions, setUserPermissions] = useState<string[] | null>(null);
  const [userPermissionError, setUserPermissionError] = useState<string | null>(null);
  const [loadingUserPermissions, setLoadingUserPermissions] = useState(false);

  const permissionNames = useMemo(() => {
    const names = new Map<string, string>();
    for (const permission of permissions) names.set(permission.id, permission.name);
    return names;
  }, [permissions]);

  const openCreate = () => {
    setEditingRole(null);
    setForm(EMPTY_FORM);
    setFormError(null);
    setFormOpen(true);
  };

  const openEdit = (role: SecurityRoleDefinition) => {
    setEditingRole(role);
    setForm({
      id: role.id,
      name: role.name,
      description: role.description,
      permissions: [...role.permissions],
    });
    setFormError(null);
    setFormOpen(true);
  };

  const togglePermission = (permissionId: string, checked: boolean) => {
    setForm((current) => ({
      ...current,
      permissions: checked
        ? Array.from(new Set([...current.permissions, permissionId]))
        : current.permissions.filter((permission) => permission !== permissionId),
    }));
  };

  const saveRole = async () => {
    setFormError(null);
    if (!form.name.trim()) {
      setFormError('A role name is required.');
      return;
    }
    if (!editingRole && !form.id.trim()) {
      setFormError('A role id is required.');
      return;
    }

    setSaving(true);
    try {
      if (editingRole) {
        await securityAPI.updateRole(editingRole.id, {
          name: form.name.trim(),
          description: form.description.trim(),
          permissions: form.permissions,
        });
        toast({ title: 'Role updated', description: `Role ${editingRole.id} was updated.` });
      } else {
        await securityAPI.createRole({
          id: form.id.trim().toLowerCase(),
          name: form.name.trim(),
          description: form.description.trim(),
          permissions: form.permissions,
        });
        toast({ title: 'Role created', description: `Role ${form.id.trim().toLowerCase()} was created.` });
      }
      setFormOpen(false);
      await refresh();
    } catch (err) {
      setFormError(err instanceof Error ? err.message : 'Failed to save the role.');
    } finally {
      setSaving(false);
    }
  };

  const deleteRole = async () => {
    if (!deleteTarget) return;
    setDeleting(true);
    try {
      await securityAPI.deleteRole(deleteTarget.id);
      toast({ title: 'Role deleted', description: `Role ${deleteTarget.id} was deleted.` });
      setDeleteTarget(null);
      await refresh();
    } catch (err) {
      toast({
        title: 'Delete failed',
        description: err instanceof Error ? err.message : 'Failed to delete the role.',
        variant: 'destructive',
      });
    } finally {
      setDeleting(false);
    }
  };

  const loadUserPermissions = async () => {
    if (!permissionUserId.trim()) {
      setUserPermissionError('Enter a user id before loading permissions.');
      return;
    }
    setLoadingUserPermissions(true);
    setUserPermissionError(null);
    try {
      setUserPermissions(await securityAPI.getUserPermissions(permissionUserId.trim()));
    } catch (err) {
      setUserPermissions(null);
      setUserPermissionError(err instanceof Error ? err.message : 'Failed to load the user permissions.');
    } finally {
      setLoadingUserPermissions(false);
    }
  };

  return (
    <div className="space-y-4">
      {error && (
        <Alert variant="destructive">
          <AlertTriangle className="h-4 w-4" />
          <AlertTitle>RBAC catalog unavailable</AlertTitle>
          <AlertDescription className="flex items-center justify-between gap-3">
            <span>{error}</span>
            <Button size="sm" variant="outline" onClick={() => void refresh()}>
              Retry
            </Button>
          </AlertDescription>
        </Alert>
      )}

      <Card>
        <CardHeader className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          <div>
            <CardTitle>Roles</CardTitle>
            <CardDescription>
              Create, edit and delete the role catalog. Built-in roles back the server&apos;s role gates and cannot be deleted.
            </CardDescription>
          </div>
          <Button onClick={openCreate}>
            <Plus className="mr-2 h-4 w-4" />
            New Role
          </Button>
        </CardHeader>
        <CardContent>
          {loading ? (
            <div className="flex items-center text-sm text-muted-foreground">
              <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              Loading role catalog...
            </div>
          ) : null}
          {!loading && !error && roles.length === 0 ? (
            <div className="rounded-lg border border-dashed p-8 text-center text-sm text-muted-foreground">
              The server returned an empty role catalog.
            </div>
          ) : null}
          <ScrollArea className={roles.length > 0 ? 'h-[420px]' : undefined}>
            <div className="space-y-3">
              {roles.map((role) => {
                const builtin = BUILTIN_ROLE_IDS[role.id] === true;
                return (
                  <div key={role.id} className="rounded-lg border p-4">
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div className="space-y-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <Shield className="h-4 w-4" aria-hidden="true" />
                          <span className="font-medium">{role.name}</span>
                          <Badge variant="outline">{role.id}</Badge>
                          {builtin && <Badge variant="secondary">built-in</Badge>}
                        </div>
                        {role.description && (
                          <p className="text-sm text-muted-foreground">{role.description}</p>
                        )}
                        <div className="flex flex-wrap gap-1">
                          {role.permissions.map((permission) => (
                            <Badge key={permission} variant="secondary">
                              {permissionNames.get(permission) ?? permission}
                            </Badge>
                          ))}
                        </div>
                      </div>
                      <div className="flex gap-2">
                        <Button size="sm" variant="outline" onClick={() => openEdit(role)}>
                          <Pencil className="mr-1 h-4 w-4" />
                          Edit
                        </Button>
                        <Button
                          size="sm"
                          variant="outline"
                          disabled={builtin}
                          title={builtin ? 'Built-in roles cannot be deleted.' : undefined}
                          onClick={() => setDeleteTarget(role)}
                        >
                          <Trash2 className="mr-1 h-4 w-4" />
                          Delete
                        </Button>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </ScrollArea>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <UserCheck className="h-5 w-5" aria-hidden="true" />
            User permissions
          </CardTitle>
          <CardDescription>
            Effective permissions for one user, resolved from the role assigned to that account.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
            <div className="flex-1 space-y-2">
              <Label htmlFor="rbac-user-permissions">User ID</Label>
              <Input
                id="rbac-user-permissions"
                placeholder="e.g. 42"
                value={permissionUserId}
                onChange={(event) => setPermissionUserId(event.target.value)}
              />
            </div>
            <Button
              variant="outline"
              onClick={loadUserPermissions}
              disabled={loadingUserPermissions}
            >
              {loadingUserPermissions ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : null}
              Load Permissions
            </Button>
          </div>
          {userPermissionError && (
            <Alert variant="destructive">
              <AlertTitle>Permissions unavailable</AlertTitle>
              <AlertDescription>{userPermissionError}</AlertDescription>
            </Alert>
          )}
          {userPermissions !== null && (
            userPermissions.length === 0 ? (
              <p className="text-sm text-muted-foreground">
                The server reports no permissions for this user.
              </p>
            ) : (
              <div className="flex flex-wrap gap-2">
                {userPermissions.map((permission) => (
                  <Badge key={permission} variant="secondary">
                    {permissionNames.get(permission) ?? permission}
                  </Badge>
                ))}
              </div>
            )
          )}
        </CardContent>
      </Card>

      <Dialog open={formOpen} onOpenChange={setFormOpen}>
        <DialogContent className="max-w-lg">
          <DialogHeader>
            <DialogTitle>{editingRole ? `Edit role ${editingRole.id}` : 'Create a role'}</DialogTitle>
            <DialogDescription>
              Role changes are written to the canonical RBAC catalog.
            </DialogDescription>
          </DialogHeader>
          <div className="space-y-4">
            {formError && (
              <Alert variant="destructive">
                <AlertTitle>Role not saved</AlertTitle>
                <AlertDescription>{formError}</AlertDescription>
              </Alert>
            )}
            <div className="space-y-2">
              <Label htmlFor="role-id">Role ID</Label>
              <Input
                id="role-id"
                value={form.id}
                disabled={editingRole !== null}
                onChange={(event) => setForm((current) => ({ ...current, id: event.target.value }))}
                placeholder="security-auditor"
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="role-name">Name</Label>
              <Input
                id="role-name"
                value={form.name}
                onChange={(event) => setForm((current) => ({ ...current, name: event.target.value }))}
                placeholder="Security auditor"
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="role-description">Description</Label>
              <Input
                id="role-description"
                value={form.description}
                onChange={(event) =>
                  setForm((current) => ({ ...current, description: event.target.value }))
                }
                placeholder="Read-only access to security reports"
              />
            </div>
            <div className="space-y-2">
              <Label>Permissions</Label>
              <div className="max-h-48 space-y-2 overflow-y-auto rounded-md border p-3">
                {permissions.length === 0 ? (
                  <p className="text-sm text-muted-foreground">No permissions are defined on the server.</p>
                ) : (
                  permissions.map((permission) => (
                    <label
                      key={permission.id}
                      htmlFor={`permission-${permission.id}`}
                      className="flex items-start gap-3 text-sm"
                    >
                      <Checkbox
                        id={`permission-${permission.id}`}
                        checked={form.permissions.includes(permission.id)}
                        onCheckedChange={(checked) =>
                          togglePermission(permission.id, checked === true)
                        }
                      />
                      <span>
                        <span className="font-medium">{permission.name}</span>
                        <span className="block text-xs text-muted-foreground">
                          {permission.description}
                        </span>
                      </span>
                    </label>
                  ))
                )}
              </div>
            </div>
            <div className="flex justify-end gap-2">
              <Button variant="outline" onClick={() => setFormOpen(false)} disabled={saving}>
                Cancel
              </Button>
              <Button onClick={saveRole} disabled={saving}>
                {saving ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : null}
                {editingRole ? 'Save Changes' : 'Create Role'}
              </Button>
            </div>
          </div>
        </DialogContent>
      </Dialog>

      <Dialog open={deleteTarget !== null} onOpenChange={(open) => !open && setDeleteTarget(null)}>
        <DialogContent className="max-w-md">
          <DialogHeader>
            <DialogTitle>Delete role</DialogTitle>
            <DialogDescription>
              {deleteTarget
                ? `Delete role ${deleteTarget.name} (${deleteTarget.id})? Users assigned to it would lose its permissions.`
                : ''}
            </DialogDescription>
          </DialogHeader>
          <div className="flex justify-end gap-2">
            <Button variant="outline" onClick={() => setDeleteTarget(null)} disabled={deleting}>
              Cancel
            </Button>
            <Button variant="destructive" onClick={deleteRole} disabled={deleting}>
              {deleting ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : null}
              Delete Role
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}

export default RoleEditorPanel;
