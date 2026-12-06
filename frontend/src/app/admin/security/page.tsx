import { redirect } from 'next/navigation';

// The routed admin surface is /admin (security, roles and audit tabs); this
// legacy page ran on mock data against routes the server does not serve.
export default function AdminSecurityRedirect() {
  redirect('/admin');
}
