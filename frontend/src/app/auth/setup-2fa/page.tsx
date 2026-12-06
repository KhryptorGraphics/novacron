'use client';

import { useState, useEffect } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { useToast } from '@/components/ui/use-toast';
import { authService } from '@/lib/auth';

export default function Setup2FAPage() {
  const [step, setStep] = useState<'setup' | 'verify' | 'complete'>('setup');
  const [isLoading, setIsLoading] = useState(false);
  const [loadingSetup, setLoadingSetup] = useState(true);
  const [verificationCode, setVerificationCode] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [qrCodeUrl, setQrCodeUrl] = useState<string>('');
  const [secret, setSecret] = useState<string>('');
  const [backupCodes, setBackupCodes] = useState<string[]>([]);
  const [setupError, setSetupError] = useState<string | null>(null);
  const router = useRouter();
  const { toast } = useToast();

  // Load 2FA setup data when component mounts
  useEffect(() => {
    let cancelled = false;
    let objectUrl: string | null = null;
    const initSetup = async () => {
      try {
        // Check if user is authenticated
        if (!authService.isAuthenticated()) {
          router.push('/auth/login');
          return;
        }

        setLoadingSetup(true);
        const setupData = await authService.setup2FA();
        if (cancelled) {
          return;
        }
        setSecret(setupData.manual_entry_key || setupData.secret);
        setBackupCodes(setupData.backup_codes || []);
        const qrCode = await authService.get2FAQRCode();
        if (cancelled) {
          return;
        }
        objectUrl = URL.createObjectURL(qrCode);
        setQrCodeUrl(objectUrl);
      } catch (error) {
        if (cancelled) {
          return;
        }
        const message = error instanceof Error ? error.message : 'Failed to initialize 2FA setup.';
        setSetupError(message);
        toast({
          title: 'Error',
          description: 'Failed to initialize 2FA setup. Please try again.',
          variant: 'destructive',
        });
      } finally {
        setLoadingSetup(false);
      }
    };

    void initSetup();
    return () => {
      cancelled = true;
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
      }
    };
  }, [router, toast]);

  const handleSkip = () => {
    router.push('/dashboard');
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

        {step === 'setup' && (
          <Card>
            <CardHeader>
              <CardTitle>Set Up Two-Factor Authentication</CardTitle>
              <CardDescription>
                Scan the QR code with your authenticator app
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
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

        {step === 'verify' && (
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

        {step === 'complete' && (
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

