'use client';

// Disable static generation for this page
export const dynamic = 'force-dynamic';

import Link from 'next/link';
import { RegistrationWizard } from '@/components/auth/RegistrationWizard';
import { RegistrationData, describeRegistrationError, toRegisterRequest } from '@/lib/validation';
import { authService } from '@/lib/auth';
import { useToast } from '@/components/ui/use-toast';

export default function RegisterPage() {
  const { toast } = useToast();

  async function onComplete(data: RegistrationData) {
    try {
      await authService.register(toRegisterRequest(data));
    } catch (error) {
      toast({
        title: 'Registration Failed',
        description: describeRegistrationError(error),
        variant: 'destructive',
      });
      throw error; // Re-throw to be handled by the wizard
    }
  }

  return (
    <div className="container relative min-h-screen flex-col items-center justify-center grid lg:max-w-none lg:grid-cols-2 lg:px-0">
      <div className="relative hidden h-full flex-col bg-muted p-10 text-white dark:border-r lg:flex">
        <div className="absolute inset-0 bg-gradient-to-b from-blue-900 to-black" />
        <div className="relative z-20 flex items-center text-lg font-medium">
          <div className="mr-2 h-8 w-8 rounded-full bg-blue-500 flex items-center justify-center">
            <span className="text-xl font-bold">N</span>
          </div>
          NovaCron
        </div>
        <div className="relative z-20 mt-auto space-y-6">
          <div className="space-y-4">
            <h2 className="text-3xl font-bold">Distributed VM Management</h2>
            <p className="text-lg text-gray-300">
              Manage KVM virtual machines across your own nodes
            </p>
          </div>
          
          <div className="grid gap-4">
            <div className="flex items-start gap-3">
              <div className="mt-1 h-5 w-5 rounded-full bg-blue-500/20 flex items-center justify-center">
                <span className="text-xs text-blue-400">✓</span>
              </div>
              <div>
                <h3 className="font-semibold">VM Lifecycle</h3>
                <p className="text-sm text-gray-400">Create, start, stop and back up KVM guests</p>
              </div>
            </div>
            
            <div className="flex items-start gap-3">
              <div className="mt-1 h-5 w-5 rounded-full bg-blue-500/20 flex items-center justify-center">
                <span className="text-xs text-blue-400">✓</span>
              </div>
              <div>
                <h3 className="font-semibold">Live Migration</h3>
                <p className="text-sm text-gray-400">Move running guests between nodes, compressed on slow links</p>
              </div>
            </div>
            
            <div className="flex items-start gap-3">
              <div className="mt-1 h-5 w-5 rounded-full bg-blue-500/20 flex items-center justify-center">
                <span className="text-xs text-blue-400">✓</span>
              </div>
              <div>
                <h3 className="font-semibold">Monitoring and Billing</h3>
                <p className="text-sm text-gray-400">VM metrics, alerts and metered usage invoices</p>
              </div>
            </div>
          </div>
        </div>
      </div>
      
      <div className="lg:p-8">
        <div className="mx-auto flex w-full flex-col justify-center space-y-6">
          <div className="flex justify-center mb-4">
            <Link href="/" className="flex items-center gap-2 text-sm text-gray-600 hover:text-gray-900 dark:text-gray-400 dark:hover:text-gray-100">
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 19l-7-7m0 0l7-7m-7 7h18" />
              </svg>
              Back to Home
            </Link>
          </div>
          
          <RegistrationWizard onComplete={onComplete} />
          
          <p className="text-center text-sm text-muted-foreground mt-4">
            Already have an account?{' '}
            <Link
              href="/auth/login"
              className="font-medium text-blue-600 hover:text-blue-500 underline underline-offset-4"
            >
              Sign in instead
            </Link>
          </p>
        </div>
      </div>
    </div>
  );
}
