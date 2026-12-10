'use client';

import { useCallback, useState, useEffect } from 'react';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Icons } from '@/components/ui/icons';
import { useToast } from '@/components/ui/use-toast';
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Badge } from '@/components/ui/badge';
import { authService, type TwoFactorStepUp } from '@/lib/auth';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';

interface TwoFactorStatus {
  enabled: boolean;
  backup_codes_remaining: number;
  setup?: boolean;
  setup_at?: string;
  last_used?: string;
}

export default function TwoFactorSettings() {
  const [status, setStatus] = useState<TwoFactorStatus>({ enabled: false, backup_codes_remaining: 0 });
  const [isLoading, setIsLoading] = useState(true);
  const [stepUp, setStepUp] = useState<TwoFactorStepUp>({ password: '', code: '', isBackupCode: false });
  const [stepUpAction, setStepUpAction] = useState<'disable' | 'regenerate' | null>(null);
  const [stepUpError, setStepUpError] = useState<string | null>(null);
  const [isDisabling, setIsDisabling] = useState(false);
  const [newBackupCodes, setNewBackupCodes] = useState<string[]>([]);
  const [isGeneratingCodes, setIsGeneratingCodes] = useState(false);
  const [showBackupCodesDialog, setShowBackupCodesDialog] = useState(false);
  const { toast } = useToast();

  const loadStatus = useCallback(async () => {
    try {
      setIsLoading(true);
      const statusData = await authService.get2FAStatus();
      setStatus(statusData);
    } catch (error) {
      console.error('Failed to load 2FA status:', error);
      toast({
        title: 'Error',
        description: 'Failed to load 2FA status. Please refresh the page.',
        variant: 'destructive',
      });
    } finally {
      setIsLoading(false);
    }
  }, [toast]);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus]);

  const openStepUp = (action: 'disable' | 'regenerate') => {
    setStepUp({ password: '', code: '', isBackupCode: false });
    setStepUpError(null);
    setStepUpAction(action);
  };

  const closeStepUp = () => {
    setStepUpAction(null);
    setStepUp({ password: '', code: '', isBackupCode: false });
    setStepUpError(null);
  };

  const handleDisable2FA = async () => {
    setIsDisabling(true);

    try {
      const response = await authService.disable2FA(stepUp);

      toast({
        title: 'Two-Factor Authentication Disabled',
        description: response.revoked_sessions
          ? `Your account is no longer protected by 2FA. ${response.revoked_sessions} other session(s) were signed out.`
          : 'Your account is no longer protected by 2FA',
      });

      setStatus({ enabled: false, backup_codes_remaining: 0 });
      closeStepUp();
    } catch (error) {
      setStepUpError(error instanceof Error ? error.message : 'Failed to disable 2FA. Please try again.');
    } finally {
      setIsDisabling(false);
    }
  };

  const handleGenerateBackupCodes = async () => {
    setIsGeneratingCodes(true);

    try {
      const response = await authService.generateBackupCodes(stepUp);
      setNewBackupCodes(response.backup_codes);
      closeStepUp();
      setShowBackupCodesDialog(true);

      // Refresh status to update backup codes count
      await loadStatus();

      toast({
        title: 'New Backup Codes Generated',
        description: 'Your old backup codes are no longer valid. Save the new ones safely.',
      });
    } catch (error) {
      setStepUpError(error instanceof Error ? error.message : 'Failed to generate new backup codes. Please try again.');
    } finally {
      setIsGeneratingCodes(false);
    }
  };

  const downloadBackupCodes = () => {
    const content = `NovaCron Two-Factor Authentication Backup Codes

Generated: ${new Date().toLocaleString()}

These codes can be used to access your account if you lose access to your authenticator app.
Each code can only be used once.

${newBackupCodes.map((code, index) => `${index + 1}. ${code}`).join('\n')}

Keep these codes safe and secure!`;

    const blob = new Blob([content], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'novacron-2fa-backup-codes.txt';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  if (isLoading) {
    return (
      <Card>
        <CardContent className="pt-6">
          <div className="flex items-center justify-center py-4">
            <Icons.spinner className="h-6 w-6 animate-spin" />
            <span className="ml-2">Loading 2FA settings...</span>
          </div>
        </CardContent>
      </Card>
    );
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Icons.shield className="h-5 w-5" />
          Two-Factor Authentication
        </CardTitle>
        <CardDescription>
          Secure your account with an additional layer of protection
        </CardDescription>
      </CardHeader>

      <CardContent className="space-y-4">
        <div className="flex items-center justify-between">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <span className="font-medium">Status:</span>
              <Badge variant={status.enabled ? 'default' : 'secondary'}>
                {status.enabled ? 'Enabled' : 'Disabled'}
              </Badge>
              {!status.enabled && status.setup ? (
                <Badge variant="outline">Setup incomplete</Badge>
              ) : null}
            </div>
            {status.enabled && (
              <p className="text-sm text-gray-600">
                {status.backup_codes_remaining} backup codes remaining
              </p>
            )}
            {!status.enabled && status.setup ? (
              <p className="text-sm text-gray-600">
                A secret was generated but no code from it has been verified, so 2FA is not
                protecting this account yet. Finish the setup to activate it.
              </p>
            ) : null}
          </div>

          {!status.enabled ? (
            <Button asChild>
              <a href="/auth/setup-2fa">
                <Icons.plus className="mr-2 h-4 w-4" />
                {status.setup ? 'Finish 2FA Setup' : 'Enable 2FA'}
              </a>
            </Button>
          ) : (
            <div className="flex gap-2">
              <Button onClick={() => openStepUp('regenerate')} variant="outline" disabled={isGeneratingCodes}>
                <Icons.refresh className="mr-2 h-4 w-4" />
                New Backup Codes
              </Button>
              <Button variant="destructive" onClick={() => openStepUp('disable')} disabled={isDisabling}>
                <Icons.x className="mr-2 h-4 w-4" />
                Disable 2FA
              </Button>

              <Dialog open={stepUpAction !== null} onOpenChange={(open) => (open ? undefined : closeStepUp())}>
                <DialogContent>
                  <DialogHeader>
                    <DialogTitle>
                      {stepUpAction === 'disable' ? 'Disable Two-Factor Authentication' : 'Generate New Backup Codes'}
                    </DialogTitle>
                    <DialogDescription>
                      Confirm with your password and a code from your authenticator app (or one unused backup code).
                      {stepUpAction === 'regenerate' ? ' Your current backup codes stop working.' : ''}
                    </DialogDescription>
                  </DialogHeader>
                  <form
                    className="space-y-4"
                    onSubmit={(event) => {
                      event.preventDefault();
                      void (stepUpAction === 'disable' ? handleDisable2FA() : handleGenerateBackupCodes());
                    }}
                  >
                    {stepUpError ? (
                      <p role="alert" className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive">
                        {stepUpError}
                      </p>
                    ) : null}
                    <div className="space-y-2">
                      <Label htmlFor="stepup-password">Password</Label>
                      <Input
                        id="stepup-password"
                        type="password"
                        autoComplete="current-password"
                        value={stepUp.password}
                        onChange={(event) => setStepUp({ ...stepUp, password: event.target.value })}
                        required
                      />
                    </div>
                    <div className="space-y-2">
                      <Label htmlFor="stepup-code">{stepUp.isBackupCode ? 'Backup code' : 'Authenticator code'}</Label>
                      <Input
                        id="stepup-code"
                        autoComplete="one-time-code"
                        inputMode={stepUp.isBackupCode ? 'text' : 'numeric'}
                        value={stepUp.code}
                        onChange={(event) => setStepUp({ ...stepUp, code: event.target.value.trim() })}
                        required
                      />
                    </div>
                    <label className="flex items-center gap-2 text-sm">
                      <input
                        type="checkbox"
                        checked={Boolean(stepUp.isBackupCode)}
                        onChange={(event) => setStepUp({ ...stepUp, isBackupCode: event.target.checked })}
                      />
                      Use a backup code instead
                    </label>
                    <DialogFooter>
                      <Button type="button" onClick={closeStepUp} variant="outline" disabled={isDisabling || isGeneratingCodes}>
                        Cancel
                      </Button>
                      <Button
                        type="submit"
                        variant={stepUpAction === 'disable' ? 'destructive' : 'default'}
                        disabled={isDisabling || isGeneratingCodes || !stepUp.password || !stepUp.code}
                      >
                        {isDisabling || isGeneratingCodes ? <Icons.spinner className="mr-2 h-4 w-4 animate-spin" /> : null}
                        {stepUpAction === 'disable' ? 'Disable 2FA' : 'Generate codes'}
                      </Button>
                    </DialogFooter>
                  </form>
                </DialogContent>
              </Dialog>
            </div>
          )}
        </div>

        {status.enabled && (
          <div className="pt-4 border-t">
            <h4 className="font-medium mb-2">Security Tips</h4>
            <ul className="text-sm text-gray-600 space-y-1">
              <li>• Keep your authenticator app updated and backed up</li>
              <li>• Store backup codes in a secure location</li>
              <li>• Generate new backup codes if you think they&apos;ve been compromised</li>
              <li>• Consider using multiple authenticator apps for redundancy</li>
            </ul>
          </div>
        )}

        {/* Backup Codes Dialog */}
        <Dialog open={showBackupCodesDialog} onOpenChange={setShowBackupCodesDialog}>
          <DialogContent className="max-w-md">
            <DialogHeader>
              <DialogTitle>New Backup Codes</DialogTitle>
              <DialogDescription>
                Save these codes in a secure location. Each code can only be used once.
              </DialogDescription>
            </DialogHeader>

            <div className="space-y-2">
              <div className="grid grid-cols-2 gap-2">
                {newBackupCodes.map((code, index) => (
                  <code
                    key={index}
                    className="bg-gray-100 dark:bg-gray-800 px-2 py-1 rounded text-sm text-center"
                  >
                    {code}
                  </code>
                ))}
              </div>
            </div>

            <DialogFooter>
              <Button onClick={downloadBackupCodes} variant="outline">
                <Icons.download className="mr-2 h-4 w-4" />
                Download
              </Button>
              <Button onClick={() => {
                setShowBackupCodesDialog(false);
                setNewBackupCodes([]);
              }}>
                Done
              </Button>
            </DialogFooter>
          </DialogContent>
        </Dialog>
      </CardContent>
    </Card>
  );
}