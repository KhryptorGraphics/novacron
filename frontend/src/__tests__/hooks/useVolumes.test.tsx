import { renderHook, waitFor } from '@testing-library/react';

import { useVolumes, VOLUMES_ADMIN_ONLY } from '@/hooks/useVolumes';
import { listVolumes } from '@/lib/graphql/volumes';

jest.mock('@/lib/graphql/volumes', () => ({
  listVolumes: jest.fn(),
  createVolume: jest.fn(),
  changeVolumeTier: jest.fn(),
}));

// One stable toast function, like the real module: a new jest.fn() per
// render would re-run every effect that lists toast as a dependency.
jest.mock('@/components/ui/use-toast', () => {
  const toast = jest.fn();
  return { useToast: () => ({ toast }) };
});

function signInAs(role: string) {
  window.localStorage.setItem('authUser', JSON.stringify({ id: 'u1', email: 'u@test.local', role }));
}

describe('useVolumes', () => {
  afterEach(() => window.localStorage.clear());

  it('does not call the admin-only volume API for a viewer and explains why', async () => {
    signInAs('viewer');
    const { result } = renderHook(() => useVolumes());

    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(listVolumes).not.toHaveBeenCalled();
    expect(result.current.restricted).toBe(true);
    expect(result.current.error).toBe(VOLUMES_ADMIN_ONLY);
  });

  it('loads volumes for an admin', async () => {
    signInAs('admin');
    (listVolumes as jest.Mock).mockResolvedValue([{ id: 'v1', name: 'data', size: 10, tier: 'HOT' }]);
    const { result } = renderHook(() => useVolumes());

    await waitFor(() => expect(result.current.volumes).toHaveLength(1));
    expect(result.current.restricted).toBe(false);
    expect(result.current.error).toBeNull();
  });
});
