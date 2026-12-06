'use client';

export const dynamic = 'force-dynamic';

import { useEffect, useRef } from 'react';
import { useRouter } from 'next/navigation';
import {
  AdmissionResponse,
  ClusterSummaryResponse,
  SessionResponse,
  OAUTH_STATE_PARAM,
  UserResponse,
  authService,
  safeRedirectPath,
} from '@/lib/auth';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Icons } from '@/components/ui/icons';
import { useToast } from '@/components/ui/use-toast';

function decodeFragmentPayload<T>(value: string | null): T | null {
  if (!value) {
    return null;
  }

  try {
    const normalized = value.replace(/-/g, '+').replace(/_/g, '/');
    const padded = normalized + '==='.slice((normalized.length + 3) % 4);
    const decoded = window.atob(padded);
    return JSON.parse(decoded) as T;
  } catch (error) {
    console.error('Failed to decode OAuth callback payload:', error);
    return null;
  }
}

export default function GitHubCallbackPage() {
  const router = useRouter();
  const { toast } = useToast();
  // The fragment and the stored state are single use; StrictMode runs this
  // effect twice in development.
  const handled = useRef(false);

  useEffect(() => {
    if (handled.current) {
      return;
    }
    handled.current = true;
    const fragment = window.location.hash.startsWith('#')
      ? window.location.hash.slice(1)
      : window.location.hash;
    const params = new URLSearchParams(fragment);
    const token = params.get('token');
    const refreshToken = params.get('refresh_token') || undefined;
    const encodedUser = params.get('user');
    const encodedMemberships = params.get('memberships');
    const encodedSelectedCluster = params.get('selected_cluster');
    const encodedSession = params.get('session');
    // redirect_to must be a same-origin path; it also carries the OAuth state
    // this tab stored when the login started, which is stripped before use.
    const requested = safeRedirectPath(params.get('redirect_to'));
    let redirectTo = '/dashboard';
    let returnedState: string | null = null;
    if (requested) {
      const target = new URL(requested, window.location.origin);
      returnedState = target.searchParams.get(OAUTH_STATE_PARAM);
      target.searchParams.delete(OAUTH_STATE_PARAM);
      redirectTo = `${target.pathname}${target.search}${target.hash}`;
    }
    const stateMatches = authService.consumeOAuthState(returnedState);
    const user = decodeFragmentPayload<UserResponse>(encodedUser);
    const memberships = decodeFragmentPayload<AdmissionResponse[]>(encodedMemberships) || [];
    const selectedCluster = decodeFragmentPayload<ClusterSummaryResponse>(encodedSelectedCluster);
    const session = decodeFragmentPayload<SessionResponse>(encodedSession);

    // Clear the fragment so the tokens do not stay in history or referrers.
    window.history.replaceState(null, '', window.location.pathname);

    if (!stateMatches || !token || !user || !session) {
      toast({
        title: 'GitHub Login Failed',
        description: stateMatches
          ? 'The GitHub callback did not include a valid session.'
          : 'The GitHub callback was not started from this browser tab.',
        variant: 'destructive',
      });
      router.replace('/auth/login');
      return;
    }

    authService.storeOAuthCallbackSession({
      token,
      ...(refreshToken ? { refreshToken } : {}),
      user,
      memberships,
      ...(selectedCluster ? { selectedCluster } : {}),
      session,
    });
    router.replace(authService.resolvePostLoginPath(memberships, selectedCluster, redirectTo));
  }, [router, toast]);

  return (
    <div className="flex min-h-screen w-full flex-col items-center justify-center px-4 py-8">
      <Card className="w-full max-w-md">
        <CardHeader className="space-y-1">
          <CardTitle className="text-2xl text-center">Finishing GitHub Sign In</CardTitle>
          <CardDescription className="text-center">
            NovaCron is restoring your memberships and selecting the best available cluster.
          </CardDescription>
        </CardHeader>
        <CardContent className="flex items-center justify-center py-8">
          <Icons.spinner className="h-6 w-6 animate-spin" />
        </CardContent>
      </Card>
    </div>
  );
}
