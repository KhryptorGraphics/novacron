import authService from '../../lib/auth';

const encodeSegment = (value: Record<string, unknown>) =>
  window.btoa(JSON.stringify(value)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');

const createToken = (payload: Record<string, unknown>) =>
  `${encodeSegment({ alg: 'HS256', typ: 'JWT' })}.${encodeSegment(payload)}.signature`;

const okJson = (payload: unknown) => ({
  ok: true,
  json: async () => payload,
});

describe('authService canonical phase 3 auth flows', () => {
  const mockFetch = jest.fn();

  beforeEach(() => {
    mockFetch.mockReset();
    global.fetch = mockFetch as unknown as typeof fetch;
    window.localStorage.clear();
  });

  function authenticateUser() {
    const token = createToken({
      sub: 'user-7',
      email: 'admin@novacron.io',
      first_name: 'Admin',
      last_name: 'User',
      role: 'admin',
      exp: Math.floor(Date.now() / 1000) + 60,
    });

    authService.setToken(token);

    return token;
  }

  it('uses canonical password recovery routes', async () => {
    mockFetch
      .mockResolvedValueOnce(okJson({ message: 'sent' }))
      .mockResolvedValueOnce(okJson({ message: 'reset' }));

    await authService.forgotPassword({ email: 'admin@novacron.io' });
    await authService.resetPassword({ token: 'reset-token', password: 'new-password' });

    expect(mockFetch).toHaveBeenNthCalledWith(
      1,
      expect.stringContaining('/api/auth/forgot-password'),
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ email: 'admin@novacron.io' }),
      }),
    );

    expect(mockFetch).toHaveBeenNthCalledWith(
      2,
      expect.stringContaining('/api/auth/reset-password'),
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ token: 'reset-token', password: 'new-password' }),
      }),
    );
  });

  it('uses the authenticated user for 2FA setup and status routes', async () => {
    const token = authenticateUser();
    mockFetch
      .mockResolvedValueOnce(okJson({ qr_code_url: 'otpauth://totp/x', secret: 'secret', backup_codes: ['A'], manual_entry_key: 'SECRET' }))
      .mockResolvedValueOnce(okJson({ enabled: true, setup: true, setup_at: '2026-04-18T00:00:00Z' }));

    await authService.setup2FA();
    const status = await authService.get2FAStatus();

    expect(mockFetch).toHaveBeenNthCalledWith(
      1,
      expect.stringContaining('/api/auth/2fa/setup'),
      expect.objectContaining({
        method: 'POST',
        headers: expect.objectContaining({
          Authorization: `Bearer ${token}`,
        }),
        body: JSON.stringify({
          user_id: 'user-7',
          account_name: 'admin@novacron.io',
        }),
      }),
    );

    expect(mockFetch).toHaveBeenNthCalledWith(
      2,
      expect.stringContaining('/api/auth/2fa/status?user_id=user-7'),
      expect.objectContaining({
        method: 'GET',
        headers: expect.objectContaining({
          Authorization: `Bearer ${token}`,
        }),
      }),
    );

    expect(status).toEqual({
      enabled: true,
      backup_codes_remaining: 0,
      setup: true,
      setup_at: '2026-04-18T00:00:00Z',
      last_used: undefined,
    });
  });

  it('uses canonical authenticated routes for 2FA verification and backup code management', async () => {
    const token = authenticateUser();
    mockFetch
      .mockResolvedValueOnce(okJson({ valid: true, token: 'verified-token' }))
      .mockResolvedValueOnce(okJson({ success: true, message: 'enabled' }))
      .mockResolvedValueOnce(okJson({ success: true, message: 'disabled' }))
      .mockResolvedValueOnce(okJson({ backup_codes: ['B1', 'B2'] }));

    await authService.verify2FASetup({ user_id: 'user-7', code: '123456' });
    await authService.enable2FA('123456');
    await authService.disable2FA({ password: 'pw', code: '654321' });
    await authService.generateBackupCodes({ password: 'pw', code: 'ABCD-EFGH', isBackupCode: true });

    expect(mockFetch).toHaveBeenNthCalledWith(
      1,
      expect.stringContaining('/api/auth/2fa/verify'),
      expect.objectContaining({
        method: 'POST',
        headers: expect.objectContaining({
          Authorization: `Bearer ${token}`,
        }),
        body: JSON.stringify({
          user_id: 'user-7',
          code: '123456',
          is_backup_code: false,
        }),
      }),
    );

    expect(mockFetch).toHaveBeenNthCalledWith(
      2,
      expect.stringContaining('/api/auth/2fa/enable'),
      expect.objectContaining({
        method: 'POST',
        headers: expect.objectContaining({
          Authorization: `Bearer ${token}`,
        }),
        body: JSON.stringify({
          user_id: 'user-7',
          code: '123456',
          is_backup_code: false,
        }),
      }),
    );

    expect(mockFetch).toHaveBeenNthCalledWith(
      3,
      expect.stringContaining('/api/auth/2fa/disable'),
      expect.objectContaining({
        method: 'POST',
        headers: expect.objectContaining({
          Authorization: `Bearer ${token}`,
        }),
        body: JSON.stringify({ password: 'pw', code: '654321', is_backup_code: false }),
      }),
    );

    expect(mockFetch).toHaveBeenNthCalledWith(
      4,
      expect.stringContaining('/api/auth/2fa/backup-codes'),
      expect.objectContaining({
        method: 'POST',
        headers: expect.objectContaining({
          Authorization: `Bearer ${token}`,
        }),
        body: JSON.stringify({ password: 'pw', code: 'ABCD-EFGH', is_backup_code: true }),
      }),
    );
  });

  it('reads the remaining backup-code count from the status route', async () => {
    authenticateUser();
    mockFetch.mockResolvedValueOnce(okJson({ enabled: true, backup_codes_remaining: 3 }));

    await expect(authService.get2FAStatus()).resolves.toMatchObject({
      enabled: true,
      backup_codes_remaining: 3,
    });
    expect(mockFetch).toHaveBeenCalledTimes(1);
    expect(mockFetch).toHaveBeenCalledWith(
      expect.stringContaining('/api/auth/2fa/status'),
      expect.objectContaining({ method: 'GET' }),
    );
  });

  it('uses the canonical login verification route for 2FA challenge completion', async () => {
    mockFetch.mockResolvedValueOnce(okJson({ token: 'verified-session', expiresAt: 'tomorrow', user: { id: 'user-7' } }));

    await authService.verify2FALogin({
      user_id: 'user-7',
      code: '654321',
      temp_token: 'temp-session',
      is_backup_code: true,
    });

    expect(mockFetch).toHaveBeenCalledWith(
      expect.stringContaining('/api/auth/2fa/verify-login'),
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({
          user_id: 'user-7',
          code: '654321',
          is_backup_code: true,
          temp_token: 'temp-session',
        }),
      }),
    );
  });

  it('sends step-up proof with is_backup_code when replacing an enabled 2FA', async () => {
    const token = authenticateUser();
    mockFetch.mockResolvedValueOnce(okJson({
      secret: 'new-secret',
      qr_code_url: 'otpauth://totp/new',
      backup_codes: ['NEW-CODE'],
      manual_entry_key: 'NEW-SECRET',
    }));

    await authService.setup2FA({ password: 'Password123!', code: 'ABCD-EFGH', isBackupCode: true });

    expect(mockFetch).toHaveBeenCalledWith(
      expect.stringContaining('/api/auth/2fa/setup'),
      expect.objectContaining({
        method: 'POST',
        headers: expect.objectContaining({ Authorization: `Bearer ${token}` }),
        body: JSON.stringify({
          user_id: 'user-7',
          account_name: 'admin@novacron.io',
          password: 'Password123!',
          code: 'ABCD-EFGH',
          is_backup_code: true,
        }),
      }),
    );
  });

  it('surfaces the plain-text server message from a refused 2FA change', async () => {
    authenticateUser();
    mockFetch.mockResolvedValueOnce({
      ok: false,
      status: 403,
      text: async () => 'invalid password or 2FA code\n',
    });

    await expect(
      authService.disable2FA({ password: 'wrong', code: '123456' }),
    ).rejects.toThrow('invalid password or 2FA code');
  });

  it('lists the caller sessions and admissions from their canonical routes', async () => {
    const token = authenticateUser();
    const sessions = [{
      id: 'session-1',
      createdAt: '2026-12-01T10:00:00Z',
      lastAccessedAt: '2026-12-02T10:00:00Z',
      expiresAt: '2026-12-09T10:00:00Z',
    }];
    const admissions = [{ admitted: true, state: 'active', clusterId: 'node-a' }];
    mockFetch
      .mockResolvedValueOnce(okJson(sessions))
      .mockResolvedValueOnce(okJson(admissions));

    await expect(authService.listSessions()).resolves.toEqual(sessions);
    await expect(authService.listAdmissions()).resolves.toEqual(admissions);

    expect(mockFetch).toHaveBeenNthCalledWith(
      1,
      expect.stringContaining('/api/auth/sessions'),
      expect.objectContaining({
        method: 'GET',
        headers: expect.objectContaining({ Authorization: `Bearer ${token}` }),
      }),
    );
    expect(mockFetch).toHaveBeenNthCalledWith(
      2,
      expect.stringContaining('/api/cluster/admissions'),
      expect.objectContaining({ method: 'GET' }),
    );
  });
});
