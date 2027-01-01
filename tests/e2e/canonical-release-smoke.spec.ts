import { expect, test } from '@playwright/test';

type CanonicalVm = {
  id: string;
  name: string;
  state: string;
  node_id: string;
  created_at: string;
  updated_at: string;
};

// Mirrors CanonicalNetwork in frontend/src/lib/api/networks.ts (GET /api/v1/networks).
type CanonicalNetwork = {
  id: string;
  name: string;
  bridge: string;
  cidr: string;
  gateway?: string | null;
  vlan_id?: number | null;
  mtu: number;
  vm_count: number;
  created_at: string;
  updated_at: string;
};

type CanonicalVmInterface = {
  id: string;
  vm_id: string;
  network_id?: string;
  name: string;
  mac_address: string;
  ip_address?: string;
  status: string;
  created_at: string;
  updated_at: string;
};

type CanonicalUser = {
  id: number;
  username: string;
  email: string;
  role: string;
  active: boolean;
  created_at: string;
  updated_at: string;
};

type CanonicalVolume = {
  id: string;
  name: string;
  size: number;
  tier: 'HOT' | 'WARM' | 'COLD';
  createdAt: string;
  updatedAt: string;
};

function encodeBase64Url(value: unknown) {
  return Buffer.from(JSON.stringify(value))
    .toString('base64')
    .replace(/\+/g, '-')
    .replace(/\//g, '_')
    .replace(/=+$/g, '');
}

function makeAdminToken() {
  const now = Math.floor(Date.now() / 1000);

  return [
    encodeBase64Url({ alg: 'HS256', typ: 'JWT' }),
    encodeBase64Url({
      sub: 'admin-1',
      email: 'admin@novacron.dev',
      first_name: 'Release',
      last_name: 'Admin',
      role: 'admin',
      roles: ['admin'],
      tenant_id: 'default',
      exp: now + 3600,
    }),
    'signature',
  ].join('.');
}

test.describe.configure({ mode: 'serial' });

test('canonical release routes load and support live rehabbed flows', async ({ page }) => {
  const now = '2026-04-18T00:00:00Z';
  const token = makeAdminToken();
  let complianceChecks = 0;
  // Every API call the pages make must have a mock that mirrors the server
  // contract; an unmocked call means the spec drifted from the app.
  const unhandledRoutes = new Set<string>();
  const browserErrors: string[] = [];
  page.on('console', (message) => {
    if (message.type() !== 'error') return;
    const text = message.text();
    // This spec mocks HTTP only; the app's own WebSocket channels have no
    // server to connect to here, and the browser logs the refused connection
    // as a console error. Transport noise for /api/ws/ is expected; every
    // other console error (and every pageerror) still fails the test.
    if (text.includes('WebSocket connection to') && text.includes('/api/ws/')) return;
    browserErrors.push(`console: ${text}`);
  });
  page.on('pageerror', (error) => browserErrors.push(`pageerror: ${error.message}`));

  const vms: CanonicalVm[] = [
    {
      id: 'vm-1',
      name: 'Alpha',
      state: 'running',
      node_id: 'node-a',
      created_at: now,
      updated_at: now,
    },
    {
      id: 'vm-2',
      name: 'Beta',
      state: 'stopped',
      node_id: 'node-b',
      created_at: now,
      updated_at: now,
    },
  ];

  const networks: CanonicalNetwork[] = [
    {
      id: 'net-1',
      name: 'Production',
      bridge: 'ncbr-net1',
      cidr: '192.168.10.0/24',
      gateway: '192.168.10.1',
      mtu: 1500,
      vm_count: 1,
      created_at: now,
      updated_at: now,
    },
  ];

  const interfacesByVm: Record<string, CanonicalVmInterface[]> = {
    'vm-1': [
      {
        id: 'eth0',
        vm_id: 'vm-1',
        network_id: 'net-1',
        name: 'eth0',
        mac_address: '00:16:3e:12:34:56',
        ip_address: '192.168.10.25',
        status: 'active',
        created_at: now,
        updated_at: now,
      },
    ],
    'vm-2': [],
  };

  const users: CanonicalUser[] = [
    {
      id: 1,
      username: 'admin',
      email: 'admin@novacron.dev',
      role: 'admin',
      active: true,
      created_at: now,
      updated_at: now,
    },
  ];

  const roleAssignments: Record<string, string[]> = {
    '1': ['admin'],
  };

  const volumes: CanonicalVolume[] = [
    {
      id: 'vol-1',
      name: 'primary-data',
      size: 100,
      tier: 'HOT',
      createdAt: now,
      updatedAt: now,
    },
  ];

  // Mirrors CurrentUserResponse in backend/cmd/api-server/auth_session.go: one
  // admitted, selected membership in the local fabric cluster.
  const localCluster = { id: 'local', name: 'local', currentNodeCount: 2 };
  const admission = {
    admitted: true,
    state: 'active',
    clusterId: 'local',
    role: 'admin',
    source: 'local-fabric',
    admittedAt: now,
    tenantId: 'default',
    selected: true,
    cluster: localCluster,
  };
  const currentSession = {
    user: {
      id: 'admin-1',
      email: 'admin@novacron.dev',
      firstName: 'Release',
      lastName: 'Admin',
      role: 'admin',
      roles: ['admin'],
      status: 'active',
      tenantId: 'default',
      two_factor_enabled: false,
    },
    admission,
    memberships: [admission],
    selectedCluster: localCluster,
    session: {
      id: 'session-1',
      expiresAt: '2099-01-01T00:00:00Z',
      createdAt: now,
      lastAccessedAt: now,
      selectedClusterId: 'local',
    },
  };

  await page.addInitScript((seedToken) => {
    window.localStorage.setItem('novacron_token', seedToken);
  }, token);

  await page.route('**/*', async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname;
    const method = request.method();

    const fulfillJson = async (body: unknown, status = 200) => {
      await route.fulfill({
        status,
        contentType: 'application/json',
        body: JSON.stringify(body),
      });
    };

    if (path === '/graphql' && method === 'POST') {
      const payload = request.postDataJSON() as { query?: string; variables?: Record<string, unknown> };
      const query = payload.query || '';

      if (query.includes('query Volumes')) {
        await fulfillJson({ data: { volumes } });
        return;
      }

      if (query.includes('mutation CreateVolume')) {
        const input = payload.variables?.input as Record<string, unknown>;
        const createdVolume: CanonicalVolume = {
          id: `vol-${volumes.length + 1}`,
          name: String(input.name),
          size: Number(input.size),
          tier: String(input.tier) as CanonicalVolume['tier'],
          createdAt: now,
          updatedAt: now,
        };
        volumes.unshift(createdVolume);
        await fulfillJson({ data: { createVolume: createdVolume } });
        return;
      }

      if (query.includes('mutation ChangeVolumeTier')) {
        const id = String(payload.variables?.id);
        const tier = String(payload.variables?.tier) as CanonicalVolume['tier'];
        const volume = volumes.find((entry) => entry.id === id);
        if (volume) {
          volume.tier = tier;
          volume.updatedAt = now;
        }
        await fulfillJson({ data: { changeVolumeTier: volume } });
        return;
      }

      await fulfillJson({ errors: [{ message: 'Unsupported GraphQL operation' }] }, 400);
      return;
    }

    if (!path.startsWith('/api/')) {
      await route.continue();
      return;
    }

    // The app restores its session from /api/auth/me on every load
    // (AuthProvider -> authService.restoreSession); without an answer here
    // AuthGuard sends the browser to /auth/login.
    if (path === '/api/auth/me' && method === 'GET') {
      await fulfillJson(currentSession);
      return;
    }

    // GET /api/v1/vms is paged (backend/cmd/api-server/vm_list.go):
    // {vms, limit, offset, has_more}, ?limit= default 100 (max 1000), ?offset=.
    if (path === '/api/v1/vms' && method === 'GET') {
      const limit = Number(url.searchParams.get('limit') ?? 100);
      const offset = Number(url.searchParams.get('offset') ?? 0);
      const page = vms.slice(offset, offset + limit);
      await fulfillJson({ vms: page, limit, offset, has_more: offset + page.length < vms.length });
      return;
    }

    const vmActionMatch = path.match(/^\/api\/v1\/vms\/([^/]+)\/(start|stop)$/);
    if (vmActionMatch && method === 'POST') {
      const [, vmId, action] = vmActionMatch;
      const vm = vms.find((entry) => entry.id === vmId);
      if (vm) {
        vm.state = action === 'start' ? 'running' : 'stopped';
        vm.updated_at = now;
      }
      // The power routes answer {id, state} (backend/cmd/api-server).
      await fulfillJson({ id: vmId, state: vm?.state ?? 'unknown' });
      return;
    }

    const vmInterfacesMatch = path.match(/^\/api\/v1\/vms\/([^/]+)\/interfaces(?:\/([^/]+))?$/);
    if (vmInterfacesMatch && method === 'GET') {
      const [, vmId] = vmInterfacesMatch;
      await fulfillJson(interfacesByVm[vmId] || []);
      return;
    }

    if (vmInterfacesMatch && method === 'POST') {
      const [, vmId] = vmInterfacesMatch;
      const payload = request.postDataJSON() as Record<string, unknown>;
      const createdInterface: CanonicalVmInterface = {
        id: `iface-${(interfacesByVm[vmId] || []).length + 1}`,
        vm_id: vmId,
        network_id: typeof payload.network_id === 'string' ? payload.network_id : undefined,
        name: String(payload.name),
        mac_address: String(payload.mac_address),
        ip_address: typeof payload.ip_address === 'string' ? payload.ip_address : undefined,
        status: 'active',
        created_at: now,
        updated_at: now,
      };
      interfacesByVm[vmId] = [...(interfacesByVm[vmId] || []), createdInterface];
      await fulfillJson(createdInterface, 201);
      return;
    }

    if (vmInterfacesMatch && method === 'DELETE') {
      const [, vmId, interfaceId] = vmInterfacesMatch;
      interfacesByVm[vmId] = (interfacesByVm[vmId] || []).filter((entry) => entry.id !== interfaceId);
      await route.fulfill({ status: 204, body: '' });
      return;
    }

    if (path === '/api/v1/monitoring/metrics' && method === 'GET') {
      await fulfillJson({
        currentCpuUsage: 42.5,
        currentMemoryUsage: 61.2,
        currentDiskUsage: 55.1,
        currentNetworkUsage: 128.4,
        history: {
          rangeSeconds: Number(url.searchParams.get('timeRange') ?? '3600'),
          bucketSeconds: 60,
          points: [
            {
              timestamp: '2026-04-17T23:59:00Z',
              cpuUsage: 40,
              memoryUsage: 60,
              diskUsage: 55,
              networkUsage: 1.2,
            },
            {
              timestamp: '2026-04-18T00:00:00Z',
              cpuUsage: 42.5,
              memoryUsage: 61.2,
              diskUsage: 55.1,
              networkUsage: 1.5,
            },
          ],
        },
      });
      return;
    }

    const vmHistoryMatch = path.match(/^\/api\/v1\/vms\/([^/]+)\/metrics\/history$/);
    if (vmHistoryMatch && method === 'GET') {
      const [, vmId] = vmHistoryMatch;
      await fulfillJson({
        id: vmId,
        range: url.searchParams.get('range') ?? '1h',
        step_seconds: 30,
        points: [
          { timestamp: '2026-04-17T23:59:00Z', cpu_usage: 12.5, memory_usage: 40 },
          { timestamp: '2026-04-18T00:00:00Z', cpu_usage: 20, memory_usage: 42 },
        ],
      });
      return;
    }

    if (path === '/api/v1/networks' && method === 'GET') {
      await fulfillJson(networks);
      return;
    }

    if (path === '/api/v1/networks' && method === 'POST') {
      const payload = request.postDataJSON() as Record<string, unknown>;
      const createdNetwork: CanonicalNetwork = {
        id: `net-${networks.length + 1}`,
        name: String(payload.name),
        bridge: `ncbr-net${networks.length + 1}`,
        cidr: String(payload.cidr),
        gateway: typeof payload.gateway === 'string' ? payload.gateway : null,
        mtu: typeof payload.mtu === 'number' ? payload.mtu : 1500,
        vm_count: 0,
        created_at: now,
        updated_at: now,
      };
      networks.unshift(createdNetwork);
      await fulfillJson(createdNetwork, 201);
      return;
    }

    const networkIdMatch = path.match(/^\/api\/v1\/networks\/([^/]+)$/);
    if (networkIdMatch && method === 'DELETE') {
      const [, networkId] = networkIdMatch;
      const index = networks.findIndex((entry) => entry.id === networkId);
      const [removed] = index >= 0 ? networks.splice(index, 1) : [];
      await fulfillJson({ id: networkId, name: removed?.name ?? '', status: 'deleted' });
      return;
    }

    if (path === '/api/admin/users' && method === 'GET') {
      await fulfillJson({
        users,
        total: users.length,
        page: 1,
        page_size: 100,
        total_pages: 1,
      });
      return;
    }

    if (path === '/api/admin/users' && method === 'POST') {
      const payload = request.postDataJSON() as Record<string, unknown>;
      const createdUser: CanonicalUser = {
        id: users.length + 1,
        username: String(payload.username),
        email: String(payload.email),
        role: typeof payload.role === 'string' ? payload.role : 'user',
        active: true,
        created_at: now,
        updated_at: now,
      };
      users.unshift(createdUser);
      roleAssignments[String(createdUser.id)] = [createdUser.role];
      await fulfillJson(createdUser, 201);
      return;
    }

    const adminUserMatch = path.match(/^\/api\/admin\/users\/(\d+)(?:\/roles)?$/);
    if (adminUserMatch && method === 'PUT') {
      const userId = Number(adminUserMatch[1]);
      const payload = request.postDataJSON() as Record<string, unknown>;
      const userRecord = users.find((entry) => entry.id === userId);
      if (userRecord) {
        userRecord.username = String(payload.username ?? userRecord.username);
        userRecord.email = String(payload.email ?? userRecord.email);
        userRecord.role = String(payload.role ?? userRecord.role);
        userRecord.active = typeof payload.active === 'boolean' ? payload.active : userRecord.active;
        userRecord.updated_at = now;
      }
      await fulfillJson(userRecord);
      return;
    }

    if (adminUserMatch && method === 'DELETE' && !path.endsWith('/roles')) {
      const userId = Number(adminUserMatch[1]);
      const index = users.findIndex((entry) => entry.id === userId);
      if (index >= 0) {
        users.splice(index, 1);
      }
      await route.fulfill({ status: 204, body: '' });
      return;
    }

    if (adminUserMatch && method === 'POST' && path.endsWith('/roles')) {
      const userId = adminUserMatch[1];
      const payload = request.postDataJSON() as { roles?: string[] };
      roleAssignments[userId] = Array.isArray(payload.roles) ? payload.roles : [];
      const userRecord = users.find((entry) => String(entry.id) === userId);
      if (userRecord && roleAssignments[userId][0]) {
        userRecord.role = roleAssignments[userId][0];
      }
      await fulfillJson({});
      return;
    }

    if (path.startsWith('/api/security/events') && method === 'GET') {
      await fulfillJson({
        events: [
          {
            id: 'evt-1',
            timestamp: now,
            type: 'threat',
            severity: 'high',
            source: 'sensor-a',
            user: 'admin@novacron.dev',
            resource: 'vm-1',
            action: 'Threat detected',
            result: 'blocked',
            details: 'Blocked suspicious login attempt',
            ip: '203.0.113.10',
          },
        ],
        total: 1,
      });
      return;
    }

    if (path === '/api/security/compliance' && method === 'GET') {
      await fulfillJson({
        compliance_score: 91,
        last_updated: now,
        frameworks: [
          { id: 'soc2', name: 'SOC 2', status: 'compliant', score: 95, description: 'No failed actions in the audit trail.' },
          { id: 'cis', name: 'CIS', status: 'partially_compliant', score: 80, description: '1 high finding is unresolved.' },
        ],
      });
      return;
    }

    if (path === '/api/security/compliance/check' && method === 'POST') {
      complianceChecks += 1;
      await fulfillJson({ jobId: `compliance-job-${complianceChecks}` });
      return;
    }

    if (path === '/api/security/vulnerabilities' && method === 'GET') {
      await fulfillJson({
        last_scan: now,
        scans: [
          {
            scan_id: 'scan-0',
            status: 'completed',
            targets: ['/etc/novacron'],
            scan_types: ['dependencies'],
            started_at: now,
            completed_at: now,
            results: { findings: [], summary: { critical: 0, high: 0, medium: 0, low: 0, info: 0 } },
          },
        ],
        summary: {
          critical: 0,
          high: 1,
          medium: 2,
          low: 1,
          info: 0,
        },
        vulnerabilities: [
          {
            id: 'finding-1',
            title: 'Sensitive configuration file detected',
            category: 'secrets',
            severity: 'high',
            target: '/etc/novacron/.env',
            description: 'A file name that commonly stores secrets.',
            recommendation: 'Move secrets into a managed secret store.',
          },
        ],
      });
      return;
    }

    if (path === '/api/security/threats' && method === 'GET') {
      await fulfillJson({
        threats: [
          { id: 'threat-1', severity: 'high' },
        ],
      });
      return;
    }

    if (path === '/api/security/rbac/roles' && method === 'GET') {
      await fulfillJson({
        roles: [
          {
            id: 'admin',
            name: 'Administrator',
            description: 'Full release-surface administration.',
            permissions: ['users:create', 'users:update', 'security:read'],
          },
          {
            id: 'operator',
            name: 'Operator',
            description: 'Operational access to VMs and monitoring.',
            permissions: ['vms:read', 'monitoring:read'],
          },
          {
            id: 'viewer',
            name: 'Viewer',
            description: 'Read-only access.',
            permissions: ['monitoring:read'],
          },
        ],
      });
      return;
    }

    if (path === '/api/security/rbac/permissions' && method === 'GET') {
      await fulfillJson({
        permissions: [
          {
            id: 'users:create',
            name: 'Create users',
            description: 'Create canonical admin users.',
          },
          {
            id: 'users:update',
            name: 'Update users',
            description: 'Update canonical admin users.',
          },
          {
            id: 'security:read',
            name: 'Read security',
            description: 'View security dashboards.',
          },
        ],
      });
      return;
    }

    const securityRoleMatch = path.match(/^\/api\/security\/rbac\/user\/([^/]+)\/roles$/);
    if (securityRoleMatch && method === 'GET') {
      const userId = securityRoleMatch[1];
      await fulfillJson({ roles: roleAssignments[userId] || [] });
      return;
    }

    if (securityRoleMatch && method === 'POST') {
      const userId = securityRoleMatch[1];
      const payload = request.postDataJSON() as { roles?: string[] };
      roleAssignments[userId] = Array.isArray(payload.roles) ? payload.roles : [];
      await fulfillJson({ roles: roleAssignments[userId] });
      return;
    }

    if (path.startsWith('/api/security/audit/events') && method === 'GET') {
      await fulfillJson({
        events: [
          {
            id: 'audit-1',
            timestamp: now,
            type: 'access',
            severity: 'info',
            source: 'audit',
            user: 'admin@novacron.dev',
            action: 'Role assignment updated',
            result: 'success',
            details: 'Administrator role assignment refreshed.',
          },
        ],
        total: 1,
      });
      return;
    }

    if (path === '/api/security/scan' && method === 'POST') {
      await fulfillJson({ scan_id: 'scan-1' }, 202);
      return;
    }

    // Get2FAStatus in backend/api/security/handlers.go for a user without 2FA.
    if (path === '/api/auth/2fa/status' && method === 'GET') {
      await fulfillJson({ enabled: false, setup: false });
      return;
    }

    // GET /api/auth/sessions: the settings page lists the caller's sessions.
    // A bare array is the contract shape; empty is honest for this fixture.
    if (path === '/api/auth/sessions' && method === 'GET') {
      await fulfillJson([]);
      return;
    }

    // GET /api/v1/monitoring/alerts: the admin header bell counts
    // unacknowledged alerts. A bare array is the contract shape.
    if (path === '/api/v1/monitoring/alerts' && method === 'GET') {
      await fulfillJson([]);
      return;
    }

    unhandledRoutes.add(`${method} ${path}`);
    await fulfillJson({ error: `Unhandled route for ${method} ${path}` }, 500);
  });

  await page.goto('/dashboard');
  await expect(page.getByRole('heading', { name: 'Dashboard' })).toBeVisible();
  await expect(page.getByText('Live operational overview for the release-candidate surface.')).toBeVisible();
  await expect(page.getByRole('link', { name: /Users/i })).toBeVisible();

  await page.goto('/vms');
  await expect(page.getByRole('heading', { name: 'Virtual Machines' })).toBeVisible();
  await expect(page.getByText('Alpha')).toBeVisible();

  await page.goto('/core/vms');
  await expect(page.getByRole('heading', { name: 'Virtual Machines' })).toBeVisible();
  await expect(page.getByText('Beta')).toBeVisible();

  await page.goto('/analytics');
  await expect(page.getByRole('heading', { name: 'Analytics' })).toBeVisible();
  await expect(page.getByText('Host metric history')).toBeVisible();
  await expect(page.getByText('VM metric history')).toBeVisible();
  await expect(
    page.getByRole('img', { name: 'Host CPU, memory and disk usage over the last 1h' }),
  ).toBeVisible();
  await expect(page.getByRole('img', { name: 'CPU and memory usage over the last 1h' })).toBeVisible();

  await page.goto('/settings');
  await expect(page.getByRole('heading', { name: 'Settings' })).toBeVisible();
  await expect(page.getByText('admin@novacron.dev')).toBeVisible();

  await page.goto('/users');
  await expect(page.getByRole('heading', { name: 'Users', exact: true })).toBeVisible();
  await expect(page.getByRole('cell', { name: 'admin@novacron.dev' })).toBeVisible();
  await page.getByRole('button', { name: 'Add User' }).click();
  await page.getByLabel('Username').fill('ops-user');
  await page.getByLabel('Email').fill('ops-user@novacron.dev');
  await page.getByLabel('Password').fill('StrongPass123!');
  await page.getByRole('button', { name: 'Create User' }).click();
  await expect(page.getByRole('cell', { name: 'ops-user', exact: true })).toBeVisible();

  await page.goto('/network');
  await expect(page.getByRole('heading', { name: 'Network', exact: true })).toBeVisible();
  await expect(page.getByText('Production', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Add Network' }).click();
  await page.getByLabel('Name').fill('Staging');
  await page.getByLabel('CIDR').fill('10.10.0.0/24');
  await page.getByLabel('Gateway (optional)').fill('10.10.0.1');
  await page.getByRole('button', { name: 'Create Network' }).click();
  await expect(page.getByText('Staging', { exact: true })).toBeVisible();

  await page.goto('/storage');
  await expect(page.getByRole('heading', { name: 'Storage' })).toBeVisible();
  await page.getByLabel('Name').fill('logs-volume');
  await page.getByLabel('Size (GiB)').fill('250');
  await page.getByRole('button', { name: 'Create Volume' }).click();
  await expect(page.getByText('logs-volume', { exact: true })).toBeVisible();

  await page.goto('/security');
  await expect(page.getByRole('heading', { name: 'Security & Compliance' })).toBeVisible();
  await page.getByRole('tab', { name: 'Compliance' }).click();
  await page.getByRole('button', { name: 'Recheck' }).first().click();
  await expect.poll(() => complianceChecks).toBe(1);

  await page.goto('/admin');
  await expect(page.getByRole('heading', { name: 'Admin Dashboard' })).toBeVisible();

  expect([...unhandledRoutes].sort()).toEqual([]);
  expect(browserErrors).toEqual([]);
});
