import { createVM, deleteVM, getVMMetrics, listNetworks } from '@/lib/api/vms';

type Call = { url: URL; method: string; body?: string | undefined; headers: Record<string, string> };

function mockFetch(status: number, body: unknown) {
  const calls: Call[] = [];
  global.fetch = jest.fn((input: RequestInfo | URL, init?: RequestInit) => {
    calls.push({
      url: new URL(String(input)),
      method: init?.method ?? 'GET',
      body: init?.body as string | undefined,
      headers: (init?.headers ?? {}) as Record<string, string>,
    });
    return Promise.resolve({
      ok: status >= 200 && status < 300,
      status,
      text: () => Promise.resolve(status === 204 ? '' : JSON.stringify(body)),
    } as Response);
  }) as jest.Mock;
  return calls;
}

describe('vms API client', () => {
  afterEach(() => {
    jest.restoreAllMocks();
    window.localStorage.clear();
  });

  it('createVM posts the contract body and returns the bare created VM', async () => {
    window.localStorage.setItem('novacron_token', 'token-123');
    const calls = mockFetch(201, { id: 'vm-1', name: 'web-01', state: 'stopped', node_id: 'node-a', placed_on: 'node-a' });

    const vm = await createVM({ name: 'web-01', vcpus: 2, memory_mb: 2048, disk_size_gb: 20, image: 'cirros.qcow2' });

    expect(vm.id).toBe('vm-1');
    expect(vm.placed_on).toBe('node-a');
    expect(calls[0].url.pathname).toBe('/api/v1/vms');
    expect(calls[0].method).toBe('POST');
    expect(calls[0].headers.Authorization).toBe('Bearer token-123');
    expect(JSON.parse(calls[0].body ?? '{}')).toEqual({
      name: 'web-01',
      vcpus: 2,
      memory_mb: 2048,
      disk_size_gb: 20,
      image: 'cirros.qcow2',
    });
  });

  it('deleteVM uses DELETE and surfaces the server message', async () => {
    const calls = mockFetch(200, { id: 'vm-1', status: 'deleted' });
    await deleteVM('vm-1');
    expect(calls[0].url.pathname).toBe('/api/v1/vms/vm-1');
    expect(calls[0].method).toBe('DELETE');

    mockFetch(500, { error: 'failed to delete VM; its record was kept' });
    await expect(deleteVM('vm-1')).rejects.toThrow('its record was kept');
  });

  it('getVMMetrics maps 204 to null and parses a sample', async () => {
    mockFetch(204, null);
    await expect(getVMMetrics('vm-1')).resolves.toBeNull();

    mockFetch(200, { id: 'vm-1', cpu_usage: 12.5, memory_usage: 40 });
    await expect(getVMMetrics('vm-1')).resolves.toEqual({ id: 'vm-1', cpu_usage: 12.5, memory_usage: 40 });
  });

  it('listNetworks reads the bare catalog array', async () => {
    const calls = mockFetch(200, [{ id: 'net-1', name: 'default', cidr: '10.0.0.0/24', shared: true }]);

    const networks = await listNetworks();

    expect(calls[0].url.pathname).toBe('/api/v1/networks');
    expect(networks).toEqual([{ id: 'net-1', name: 'default', cidr: '10.0.0.0/24', shared: true }]);
  });
});
