'use client';

export const dynamic = 'force-dynamic';

import { useCallback, useEffect, useState } from 'react';
import Link from 'next/link';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Skeleton } from '@/components/ui/skeleton';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import AuthGuard from '@/components/auth/AuthGuard';
import TwoFactorSettings from '@/components/auth/TwoFactorSettings';
import { useAuth } from '@/hooks/useAuth';
import { authService, type SessionResponse } from '@/lib/auth';
import { KeyRound, Monitor, Settings, Shield, UserCircle2 } from 'lucide-react';

function formatSessionTime(value: string | undefined): string {
  if (!value) {
    return 'Unknown';
  }
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? 'Unknown' : parsed.toLocaleString();
}

// Order matters: Edge and Chrome also say "Safari", Android says "Linux" and
// iOS says "Mac OS X".
const BROWSERS: ReadonlyArray<readonly [RegExp, string]> = [
  [/Edg(A|iOS)?\//, 'Edge'],
  [/OPR\//, 'Opera'],
  [/Firefox\/|FxiOS\//, 'Firefox'],
  [/Chrome\/|CriOS\//, 'Chrome'],
  [/Safari\//, 'Safari'],
];
const SYSTEMS: ReadonlyArray<readonly [RegExp, string]> = [
  [/Windows/, 'Windows'],
  [/Android/, 'Android'],
  [/iPhone|iPad/, 'iOS'],
  [/Mac OS X/, 'macOS'],
  [/Linux/, 'Linux'],
];

/** "Firefox on Linux" for a browser's User-Agent; any other agent as sent. */
function describeDevice(userAgent: string | undefined): string {
  if (!userAgent) {
    return 'Unknown device';
  }
  const browser = BROWSERS.find(([pattern]) => pattern.test(userAgent))?.[1];
  if (!browser) {
    return userAgent;
  }
  const system = SYSTEMS.find(([pattern]) => pattern.test(userAgent))?.[1];
  return system ? `${browser} on ${system}` : browser;
}

/**
 * The caller's live sessions (GET /api/auth/sessions) with the sign-in device
 * and address, and revocation of one or of every other one, each confirmed.
 */
function ActiveSessionsCard() {
  const [sessions, setSessions] = useState<SessionResponse[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [pending, setPending] = useState<SessionResponse | 'others' | null>(null);
  const [isRevoking, setIsRevoking] = useState(false);
  const [revokeError, setRevokeError] = useState<string | null>(null);

  const loadSessions = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      setSessions(await authService.listSessions());
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : 'Failed to load active sessions.');
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadSessions();
  }, [loadSessions]);

  const confirmRevoke = async () => {
    if (!pending) {
      return;
    }
    setIsRevoking(true);
    setRevokeError(null);
    try {
      if (pending === 'others') {
        await authService.revokeOtherSessions();
      } else {
        await authService.revokeSession(pending.id);
      }
    } catch (failure) {
      setRevokeError(failure instanceof Error ? failure.message : 'The session could not be revoked.');
    } finally {
      setIsRevoking(false);
      setPending(null);
    }
    // Reload either way: a failed revoke may mean the session already ended.
    await loadSessions();
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Monitor className="h-5 w-5" />
          Active Sessions
        </CardTitle>
        <CardDescription>
          Where your account is signed in. Revoke any session you do not recognize.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {revokeError ? (
          <Alert variant="destructive">
            <AlertTitle>Session not revoked</AlertTitle>
            <AlertDescription>{revokeError}</AlertDescription>
          </Alert>
        ) : null}
        {isLoading ? (
          <div className="space-y-2" aria-busy="true">
            <Skeleton className="h-10 w-full" />
            <Skeleton className="h-10 w-full" />
          </div>
        ) : error ? (
          <Alert variant="destructive">
            <AlertTitle>Sessions could not be loaded</AlertTitle>
            <AlertDescription className="space-y-3">
              <p>{error}</p>
              <Button variant="outline" size="sm" onClick={() => void loadSessions()}>
                Retry
              </Button>
            </AlertDescription>
          </Alert>
        ) : sessions && sessions.length > 0 ? (
          <>
            <div className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Device</TableHead>
                    <TableHead>IP address</TableHead>
                    <TableHead>Created</TableHead>
                    <TableHead>Last activity</TableHead>
                    <TableHead>Expires</TableHead>
                    <TableHead><span className="sr-only">Actions</span></TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {sessions.map((session) => (
                    <TableRow key={session.id}>
                      <TableCell title={session.userAgent}>
                        <span className="break-all">{describeDevice(session.userAgent)}</span>
                        {session.current ? (
                          <Badge variant="secondary" className="ml-2">This session</Badge>
                        ) : null}
                      </TableCell>
                      <TableCell className="font-mono text-xs">{session.ipAddress ?? 'Unknown'}</TableCell>
                      <TableCell>{formatSessionTime(session.createdAt)}</TableCell>
                      <TableCell>{formatSessionTime(session.lastAccessedAt)}</TableCell>
                      <TableCell>{formatSessionTime(session.expiresAt)}</TableCell>
                      <TableCell className="text-right">
                        {session.current ? null : (
                          <Button
                            variant="outline"
                            size="sm"
                            onClick={() => setPending(session)}
                            aria-label={`Revoke session on ${describeDevice(session.userAgent)} from ${session.ipAddress ?? 'an unknown address'}`}
                          >
                            Revoke
                          </Button>
                        )}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
            {sessions.some((session) => !session.current) ? (
              <Button variant="outline" size="sm" onClick={() => setPending('others')}>
                Sign out all other sessions
              </Button>
            ) : null}
          </>
        ) : (
          <p className="text-sm text-muted-foreground">No active sessions were reported.</p>
        )}
        <p className="text-sm text-muted-foreground">
          Device and IP address are those of the sign-in. Logging out ends this session; signing in
          again ends your oldest session beyond the server&apos;s configured session limit.
        </p>
      </CardContent>

      <Dialog open={pending !== null} onOpenChange={(open) => { if (!open && !isRevoking) setPending(null); }}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>{pending === 'others' ? 'Sign out all other sessions?' : 'Revoke this session?'}</DialogTitle>
            <DialogDescription>
              {pending === 'others'
                ? 'Every session except this one ends immediately and has to sign in again.'
                : pending
                  ? `The session on ${describeDevice(pending.userAgent)} from ${pending.ipAddress ?? 'an unknown address'} ends immediately and has to sign in again.`
                  : ''}
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setPending(null)} disabled={isRevoking}>
              Cancel
            </Button>
            <Button variant="destructive" onClick={() => void confirmRevoke()} disabled={isRevoking}>
              {pending === 'others' ? 'Sign out others' : 'Revoke session'}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </Card>
  );
}

export default function SettingsPage() {
  const { user } = useAuth();
  const roles = user?.roles?.length ? user.roles : user?.role ? [user.role] : [];

  return (
    <AuthGuard>
      <div className="container mx-auto space-y-6 p-6">
        <div className="flex flex-col gap-2 md:flex-row md:items-end md:justify-between">
          <div>
            <h1 className="text-3xl font-bold">Settings</h1>
            <p className="text-muted-foreground">
              Account and security preferences only. Global system configuration is out of scope for the release candidate.
            </p>
          </div>
          <Badge variant="outline">Account & Security Only</Badge>
        </div>

        <Alert>
          <Settings className="h-4 w-4" />
          <AlertTitle>Scoped release surface</AlertTitle>
          <AlertDescription>
            Notification, backup, API, and infrastructure settings were removed from this routed page because they do not have a live canonical backend.
          </AlertDescription>
        </Alert>

        <div className="grid gap-6 lg:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <UserCircle2 className="h-5 w-5" />
                Account
              </CardTitle>
              <CardDescription>Identity information derived from the current canonical auth token.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="rounded-lg border p-4">
                <div className="text-sm font-medium text-muted-foreground">Email</div>
                <div className="mt-1 font-medium">{user?.email || 'Unknown user'}</div>
              </div>
              <div className="rounded-lg border p-4">
                <div className="text-sm font-medium text-muted-foreground">Name</div>
                <div className="mt-1 font-medium">
                  {[user?.firstName, user?.lastName].filter(Boolean).join(' ') || 'Not provided'}
                </div>
              </div>
              <div className="rounded-lg border p-4">
                <div className="text-sm font-medium text-muted-foreground">Roles</div>
                <div className="mt-2 flex flex-wrap gap-2">
                  {roles.length > 0 ? roles.map((role) => (
                    <Badge key={role} variant="secondary">{role}</Badge>
                  )) : <span className="text-sm text-muted-foreground">No roles present in the session token.</span>}
                </div>
              </div>
              <div className="rounded-lg border p-4">
                <div className="text-sm font-medium text-muted-foreground">Tenant</div>
                <div className="mt-1 font-medium">{user?.tenantId || 'default'}</div>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Shield className="h-5 w-5" />
                Security Scope
              </CardTitle>
              <CardDescription>Release-candidate settings are limited to authentication and session security.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4 text-sm text-muted-foreground">
              <div className="rounded-lg border p-4">
                <div className="flex items-center gap-2 font-medium text-foreground">
                  <KeyRound className="h-4 w-4" />
                  Password reset
                </div>
                <p className="mt-2">Password reset is live through the canonical auth surface and available from the login flow.</p>
              </div>
              <div className="rounded-lg border p-4">
                <div className="font-medium text-foreground">Email verification</div>
                <p className="mt-2">
                  Verification links and resends are handled on the{' '}
                  <Link href="/auth/verify-email" className="underline underline-offset-4">
                    email verification page
                  </Link>
                  , not from this page.
                </p>
              </div>
              <div className="rounded-lg border p-4">
                <div className="font-medium text-foreground">Global system configuration</div>
                <p className="mt-2">Infrastructure-wide settings belong to deferred admin features and are not exposed here.</p>
              </div>
            </CardContent>
          </Card>
        </div>

        <ActiveSessionsCard />

        <TwoFactorSettings />
      </div>
    </AuthGuard>
  );
}
