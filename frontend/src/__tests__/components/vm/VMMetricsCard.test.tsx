import { render, screen } from '@testing-library/react';
import { axe, toHaveNoViolations } from 'jest-axe';

import { VMMetricsCard } from '@/components/vm/VMMetricsCard';

expect.extend(toHaveNoViolations);

const VM_ID = '11111111-1111-1111-1111-111111111111';

function mockFetch(status: number, body: unknown) {
  global.fetch = jest.fn(() =>
    Promise.resolve({
      ok: status >= 200 && status < 300,
      status,
      text: () => Promise.resolve(status === 204 ? '' : JSON.stringify(body)),
    } as Response),
  ) as jest.Mock;
}

describe('VMMetricsCard', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('shows an honest empty state when the VM has no sample (204)', async () => {
    mockFetch(204, null);
    const { container } = render(<VMMetricsCard vmId={VM_ID} pollMs={60_000} />);

    expect(await screen.findByText(/No metrics sample has been recorded/)).toBeInTheDocument();
    expect((global.fetch as jest.Mock).mock.calls[0][0]).toMatch(new RegExp(`/api/v1/vms/${VM_ID}/metrics$`));
    expect(await axe(container)).toHaveNoViolations();
  });

  it('renders the newest CPU and memory percentages', async () => {
    mockFetch(200, { id: VM_ID, cpu_usage: 12.5, memory_usage: 40 });
    render(<VMMetricsCard vmId={VM_ID} pollMs={60_000} />);

    expect(await screen.findByText('12.5%')).toBeInTheDocument();
    expect(screen.getByText('40.0%')).toBeInTheDocument();
    expect(screen.getByLabelText('CPU usage')).toHaveAttribute('aria-valuenow', '12.5');
  });

  it('surfaces a metrics query failure', async () => {
    mockFetch(500, { error: 'failed to query VM metrics' });
    render(<VMMetricsCard vmId={VM_ID} pollMs={60_000} />);

    expect(await screen.findByRole('alert')).toHaveTextContent('failed to query VM metrics');
  });
});
