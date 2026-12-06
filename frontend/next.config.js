/** @type {import('next').NextConfig} */
const nextConfig = {
  // No remote image hosts: /_next/image only optimises files under public/,
  // so it cannot be used to make this server fetch arbitrary URLs.
  images: {
    remotePatterns: [],
  },

  async redirects() {
    return [
      {
        source: '/login',
        destination: '/auth/login',
        permanent: true,
      },
      {
        source: '/register',
        destination: '/auth/register',
        permanent: true,
      },
    ];
  },

  // The Content-Security-Policy carries a per-request nonce and is set in
  // src/middleware.ts; these headers are static.
  async headers() {
    return [
      {
        source: '/:path*',
        headers: [
          { key: 'X-Frame-Options', value: 'DENY' },
          { key: 'X-Content-Type-Options', value: 'nosniff' },
          { key: 'Referrer-Policy', value: 'strict-origin-when-cross-origin' },
          { key: 'Permissions-Policy', value: 'camera=(), microphone=(), geolocation=(), payment=()' },
          { key: 'Cross-Origin-Opener-Policy', value: 'same-origin' },
        ],
      },
    ];
  },

  // docker/frontend.Dockerfile ships .next/standalone (server.js plus only
  // the traced runtime dependencies) instead of the whole node_modules tree.
  output: 'standalone',
  // Trace from this directory: a lockfile further up (the repo root) would
  // otherwise nest server.js under that path inside .next/standalone.
  outputFileTracingRoot: __dirname,

  poweredByHeader: false,
  reactStrictMode: true,
  trailingSlash: false,

  // `npm run lint` and `npx tsc --noEmit` are separate CI gates; the build
  // fails on a type or lint error as well rather than shipping it.
  eslint: {
    ignoreDuringBuilds: false,
  },
  typescript: {
    ignoreBuildErrors: false,
  },

  // The API origin is NEXT_PUBLIC_API_URL, inlined at build time; unset means
  // same origin (src/lib/api/origin.ts).
};

module.exports = nextConfig;
