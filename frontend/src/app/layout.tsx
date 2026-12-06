import type { Metadata } from 'next';
import { headers } from 'next/headers';
import './globals.css';

// Import components
import { ThemeProvider } from '@/components/theme-provider';
import { Toaster } from '@/components/ui/toaster';
import { QueryProvider } from '@/providers/query-provider';
import { AuthProvider } from '@/hooks/useAuth';
import { RBACProvider } from '@/contexts/RBACContext';
import { ErrorBoundary } from '@/components/error-boundary';

// Metadata for the application
export const metadata: Metadata = {
  title: 'NovaCron - Distributed Cloud Hypervisor',
  description: 'Next-generation distributed cloud hypervisor with advanced monitoring and management',
};

// Every page renders per request: the CSP nonce (src/middleware.ts) differs
// on each response, so no HTML may be prerendered with a stale one.
export const dynamic = 'force-dynamic';

export default async function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const nonce = (await headers()).get('x-nonce') ?? undefined;
  return (
    <html lang="en" suppressHydrationWarning>
      <body className="font-sans antialiased">
        <ErrorBoundary>
          <AuthProvider>
            <RBACProvider>
              <QueryProvider>
                <ThemeProvider attribute="class" defaultTheme="system" enableSystem {...(nonce ? { nonce } : {})}>
                  {children}
                  <Toaster />
                </ThemeProvider>
              </QueryProvider>
            </RBACProvider>
          </AuthProvider>
        </ErrorBoundary>
      </body>
    </html>
  );
}
