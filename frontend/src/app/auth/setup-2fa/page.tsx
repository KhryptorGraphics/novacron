'use client';

import { useState, useEffect, useCallback, useRef } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { useToast } from '@/components/ui/use-toast';
import { authService, type TwoFactorStepUp } from '@/lib/auth';

/**
 * Starts (or, when 2FA is already enabled, replaces) the TOTP secret.
 *
 * The canonical contract makes POST /api/auth/2fa/setup require step-up proof
 * `{password, code, is_backup_code?}` once 2FA is enabled (400 when missing,
 * 403 when wrong, 429 after repeated failures), so the page asks for the
 * current factor before calling it instead of surfacing a bare 400.
 */
export default function Setup2FAPage() {
  const [gate, setGate] = useState<'checking' | 'step-up' | 'ready'>('checking');
  const [step, setStep] = useState<'setup' | 'verify' | 'complete'>('setup');
  const [isLoading, setIsLoading] = useState(false);
  const [loadingSetup, setLoadingSetup] = useState(true);
  const [verificationCode, setVerificationCode] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [qrCodeUrl, setQrCodeUrl] = useState<string>('');
  const [secret, setSecret] = useState<string>('');
  const [backupCodes, setBackupCodes] = useState<string[]>([]);
  const [setupError, setSetupError] = useState<string | null>(null);
  const [replacedExisting, setReplacedExisting] = useState(false);
  const [stepUp, setStepUp] = useState<TwoFactorStepUp>({ password: '', code: '', isBackupCode: false });
  const router = useRouter();
  const { toast } = useToast();
  const objectUrlRef = useRef<string | null>(null);

  const runSetup = useCallback(async (proof?: TwoFactorStepUp): Promise<boolean> => {
    setLoadingSetup(true);
    setSetupError(null);
    try {
      const setupData = await authService.setup2FA(proof);
      setSecret(setupData.manual_entry_key || setupData.secret);
      setBackupCodes(setupData.backup_codes || []);
      setReplacedExisting(Boolean(proof));
      const qrCode = await authService.get2FAQRCode();
      const objectUrl = URL.createObjectURL(qrCode);
      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current);
      }
      objectUrlRef.current = objectUrl;
      setQrCodeUrl(objectUrl);
      setGate('ready');
      return true;
    } catch (setupFailure) {
      // The server's message is the contract's 400/403/429 explanation.
      setSetupError(setupFailure instanceof Error ? setupFailure.message : 'Failed to initialize 2FA setup.');
      return false;
    } finally {
      setLoadingSetup(false);
    }
  }, []);

  // Load the current 2FA state first: an enabled account must confirm the
  // current factor before the server will replace the secret.
  useEffect(() => {
    let cancelled = false;
    const initSetup = async () => {
      if (!authService.isAuthenticated()) {
        router.push('/auth/login');
        return;
      }

      setLoadingSetup(true);
      try {
        const status = await authService.get2FAStatus();
        if (cancelled) {
          return;
        }
        setLoadingSetup(false);
        if (status.enabled) {
          setGate('step-up');
          return;
        }
        await runSetup();
      } catch (statusFailure) {
        if (cancelled) {
          return;
        }
        const message = statusFailure instanceof Error
          ? statusFailure.message
          : 'Failed to initialize 2FA setup.';
        setSetupError(message);
        setLoadingSetup(false);
        toast({
          title: 'Error',
          description: 'Failed to load your 2FA state. Please try again.',
          variant: 'destructive',
        });
      }
    };

    void initSetup();
    return () => {
      cancelled = true;
      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current);
        objectUrlRef.current = null;
      }
    };
  }, [router, toast, runSetup]);

  const handleSkip = () => {
    router.push('/dashboard');
  };

  const handleStepUp = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!stepUp.password || !stepUp.code) {
      setSetupError('Enter your password and a current 2FA code.');
      return;
    }
    await runSetup(stepUp);
  };

  const handleVerifyCode = async (e: React.FormEvent) => {
    e.preventDefault();

    if (!verificationCode || verificationCode.length !== 6) {
      setError('Please enter a 6-digit verification code');
      return;
    }

    setIsLoading(true);
    setError(null);

    try {
      const user = authService.getCurrentUser();
      if (!user) {
        throw new Error('User not authenticated');
      }

      const verifyResponse = await authService.verify2FASetup({
        user_id: user.id,
        code: verificationCode,
      });

      if (verifyResponse.valid) {
        await authService.enable2FA(verificationCode);
        setStep('complete');
        toast({
          title: 'Two-Factor Authentication Enabled',
          description: 'Your account is now secured with 2FA',
        });
      } else {
        throw new Error(verifyResponse.error || 'Verification failed');
      }
    } catch (error) {
      console.error('2FA verification failed:', error);
      const errorMessage = error instanceof Error ? error.message : 'Invalid verification code. Please try again.';
      setError(errorMessage);
    } finally {
      setIsLoading(false);
    }
  };

  const handleComplete = () => {
    router.push('/dashboard');
  };

  return (
    <div className="container relative min-h-screen flex-col items-center justify-center grid lg:max-w-none lg:px-0">
      <div className="mx-auto flex w-full flex-col justify-center space-y-6 sm:w-[480px]">
        <div className="flex justify-center mb-4">
          <Link href="/dashboard" className="flex items-center gap-2 text-sm text-gray-600 hover:text-gray-900">
            ← Skip to Dashboard
          </Link>
        </div>

        {gate === 'checking' && (
          <Card>
            <CardContent className="pt-6">
              <div className="flex justify-center py-8">
                <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-gray-900" />
              </div>
            </CardContent>
          </Card>
        )}

        {gate === 'step-up' && (
          <Card>
            <CardHeader>
              <CardTitle>Confirm Your Current 2FA</CardTitle>
              <CardDescription>
                Two-factor authentication is already enabled for this account. Replacing its secret
                requires your password and a current authenticator code (or one unused backup code).
              </CardDescription>
            </CardHeader>
            <CardContent>
              <form onSubmit={handleStepUp} className="space-y-4">
                {setupError ? (
                  <div role="alert" className="rounded-md border border-destructive/40 bg-destructive/10 p-4 text-sm text-destructive">
                    {setupError}
                  </div>
                ) : null}
                <div className="space-y-2">
                  <Label htmlFor="stepup-password">Password</Label>
                  <Input
                    id="stepup-password"
                    type="password"
                    autoComplete="current-password"
                    value={stepUp.password}
                    onChange={(event) => setStepUp({ ...stepUp, password: event.target.value })}
                    disabled={loadingSetup}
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
                    disabled={loadingSetup}
                  />
                </div>
                <label className="flex items-center gap-2 text-sm">
                  <input
                    type="checkbox"
                    checked={Boolean(stepUp.isBackupCode)}
                    onChange={(event) => setStepUp({ ...stepUp, isBackupCode: event.target.checked })}
                    disabled={loadingSetup}
                  />
                  Use a backup code instead
                </label>
                <div className="flex gap-2">
                  <Button
                    type="submit"
                    className="flex-1"
                    disabled={loadingSetup || !stepUp.password || !stepUp.code}
                  >
                    {loadingSetup ? 'Confirming...' : 'Replace 2FA Secret'}
                  </Button>
                  <Button type="button" onClick={handleSkip} variant="outline" disabled={loadingSetup}>
                    Skip
                  </Button>
                </div>
              </form>
            </CardContent>
          </Card>
        )}

        {gate === 'ready' && step === 'setup' && (
          <Card>
            <CardHeader>
              <CardTitle>Set Up Two-Factor Authentication</CardTitle>
              <CardDescription>
                Scan the QR code with your authenticator app
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              {replacedExisting && (
                <div className="rounded-md border border-amber-500/40 bg-amber-500/10 p-4 text-sm">
                  Your previous 2FA secret and backup codes are no longer valid once you verify a code
                  from the new secret below.
                </div>
              )}
              {loadingSetup ? (
                <div className="flex justify-center py-8">
                  <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-gray-900" />
                </div>
              ) : setupError ? (
                <div role="alert" className="rounded-md border border-destructive/40 bg-destructive/10 p-4 text-sm text-destructive">
                  {setupError}
                </div>
              ) : (
                <>
                  <div className="flex justify-center">
                    {qrCodeUrl && (
                      // eslint-disable-next-line @next/next/no-img-element -- a blob: URL from the API, not an optimisable asset
                      <img src={qrCodeUrl} alt="2FA QR code" width={200} height={200} className="w-48 h-48" />
                    )}
                  </div>
                  <div className="text-center">
                    <p className="text-sm text-gray-600 mb-2">Or enter this code manually:</p>
                    <code className="bg-gray-100 px-3 py-1 rounded">{secret}</code>
                  </div>
                  <div className="space-y-2">
                    <Label>Backup Codes</Label>
                    <div className="grid grid-cols-2 gap-2">
                      {backupCodes.map((code, index) => (
                        <code key={index} className="bg-gray-100 px-2 py-1 rounded text-sm">
                          {code}
                        </code>
                      ))}
                    </div>
                  </div>
                </>
              )}
              <div className="flex gap-2">
                <Button onClick={() => setStep('verify')} className="flex-1" disabled={loadingSetup || Boolean(setupError)}>
                  Continue to Verification
                </Button>
                <Button onClick={handleSkip} variant="outline" disabled={loadingSetup}>
                  Skip
                </Button>
              </div>
            </CardContent>
          </Card>
        )}

        {gate === 'ready' && step === 'verify' && (
          <Card>
            <CardHeader>
              <CardTitle>Verify Your Setup</CardTitle>
              <CardDescription>
                Enter the 6-digit code from your authenticator app
              </CardDescription>
            </CardHeader>
            <CardContent>
              <form onSubmit={handleVerifyCode} className="space-y-4">
                <div className="space-y-2">
                  <Label htmlFor="code">Verification Code</Label>
                  <Input
                    id="code"
                    type="text"
                    placeholder="000000"
                    value={verificationCode}
                    onChange={(e) => setVerificationCode(e.target.value)}
                    maxLength={6}
                    disabled={isLoading}
                  />
                  {error && <p className="text-sm text-red-600">{error}</p>}
                </div>
                <Button type="submit" className="w-full" disabled={isLoading}>
                  {isLoading ? 'Verifying...' : 'Verify and Enable 2FA'}
                </Button>
              </form>
            </CardContent>
          </Card>
        )}

        {gate === 'ready' && step === 'complete' && (
          <Card>
            <CardHeader>
              <CardTitle>Setup Complete!</CardTitle>
              <CardDescription>
                Two-factor authentication has been enabled for your account
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="text-center space-y-4">
                <div className="text-green-600 text-6xl">✓</div>
                <p>Your account is now more secure</p>
                <Button onClick={handleComplete} className="w-full">
                  Continue to Dashboard
                </Button>
              </div>
            </CardContent>
          </Card>
        )}
      </div>
    </div>
  );
}
