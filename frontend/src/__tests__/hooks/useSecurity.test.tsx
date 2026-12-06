import { renderHook, waitFor } from '@testing-library/react';
import { useCompliance, useSecurityEvents } from '../../hooks/useSecurity';
import { securityAPI } from '../../lib/api/security';

jest.mock('../../lib/api/security', () => ({
  securityAPI: {
    getSecurityEvents: jest.fn(),
    acknowledgeSecurityEvent: jest.fn(),
    getComplianceRequirements: jest.fn(),
    getComplianceByCategory: jest.fn(),
    triggerComplianceCheck: jest.fn(),
  },
}));

let mockIsAdmin = true;
jest.mock('@/lib/roles', () => ({
  ...jest.requireActual('@/lib/roles'),
  isAdminRole: () => mockIsAdmin,
}));

// One stable toast function, like the real module: a new jest.fn() per
// render would re-run every effect that lists toast as a dependency.
jest.mock('../../components/ui/use-toast', () => {
  const toast = jest.fn();
  return { useToast: () => ({ toast }) };
});

describe('useSecurity hooks', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockIsAdmin = true;
  });

  it('requests nothing for a non-admin and reports the hooks as restricted', () => {
    mockIsAdmin = false;

    const { result: events, unmount: unmountEvents } = renderHook(() => useSecurityEvents(true, 10));
    const { result: compliance, unmount: unmountCompliance } = renderHook(() => useCompliance());

    expect(events.current).toMatchObject({ restricted: true, loading: false, error: null, events: [] });
    expect(compliance.current).toMatchObject({ restricted: true, loading: false, error: null });
    expect(securityAPI.getSecurityEvents).not.toHaveBeenCalled();
    expect(securityAPI.getComplianceRequirements).not.toHaveBeenCalled();
    unmountEvents();
    unmountCompliance();
  });

  it('returns an honest empty state when security events fail to load', async () => {
    (securityAPI.getSecurityEvents as jest.Mock).mockRejectedValueOnce(
      new Error('events unavailable'),
    );

    const { result } = renderHook(() => useSecurityEvents(false));

    await waitFor(() => {
      expect(result.current.loading).toBe(false);
    });

    expect(result.current.error).toBe('events unavailable');
    expect(result.current.events).toEqual([]);
    expect(result.current.total).toBe(0);
  });

  it('returns an honest empty state when compliance data fails to load', async () => {
    (securityAPI.getComplianceRequirements as jest.Mock).mockRejectedValueOnce(
      new Error('compliance unavailable'),
    );
    (securityAPI.getComplianceByCategory as jest.Mock).mockRejectedValueOnce(
      new Error('compliance unavailable'),
    );

    const { result } = renderHook(() => useCompliance());

    await waitFor(() => {
      expect(result.current.loading).toBe(false);
    });

    expect(result.current.error).toBe('compliance unavailable');
    expect(result.current.requirements).toEqual([]);
    expect(result.current.categoryBreakdown).toEqual([]);
  });
});
