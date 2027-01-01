import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe, toHaveNoViolations } from 'jest-axe';
import type { ReactNode } from 'react';

import { VMMetricsCard } from '@/components/vm/VMMetricsCard';

expect.extend(toHaveNoViolations);

// jsdom has no layout, so recharts draws nothing; show the series it was given.
jest.mock('recharts', () => {
  const Nothing = () => null;
  return {
    ResponsiveContainer: ({ children }: { children: ReactNode }) => <>{children}</>,
    LineChart: ({ data }: { data: unknown }) => <output aria-label="chart data">{JSON.stringify(data)}</output>,
    CartesianGrid: Nothing,
    Line: Nothing,
    Tooltip: Nothing,
    XAxis: Nothing,
    YAxis: Nothing,
  };
});

const VM_ID = '11111111-1111-1111-1111-111111111111';

type Reply = { status: number; body?: unknown };

const sample: Reply = { status: 200, body: { id: VM_ID, cpu_usage: 12.5, memory_usage: 40 } };

const at = (minute: number, second = 0) => Date.UTC(2027, 0, 1, 12, minute, second);

const point = (time: number, cpu: number | null, memory: number) => ({
  timestamp: new Date(time).toISOString(),
  cpu_usage: cpu,
  memory_usage: memory,
});

function historyReply(range: string, points: unknown[], step = 30): Reply {
  return { status: 200, body: { id: VM_ID, range, step_seconds: step, points } };
}

// Answers the latest-sample route with latest and the history route with
// history(range); returns the requested URLs.
function mockFetch(latest: Reply, history: (range: string) => Reply = (range) => historyReply(range, [])) {
  const urls: string[] = [];
  global.fetch = jest.fn((input: string) => {
    urls.push(String(input));
    const url = new URL(String(input));
    const reply = url.pathname.endsWith('/history') ? history(url.searchParams.get('range') ?? '') : latest;
    return Promise.resolve({
      ok: reply.status >= 200 && reply.status < 300,
      status: reply.status,
      text: () => Promise.resolve(reply.status === 204 ? '' : JSON.stringify(reply.body)),
    } as Response);
  }) as unknown as typeof fetch;
  return urls;
}

describe('VMMetricsCard', () => {
  it('shows an honest empty state when the VM has no sample (204)', async () => {
    const urls = mockFetch({ status: 204 });
    const { container } = render(<VMMetricsCard vmId={VM_ID} pollMs={60_000} />);

    expect(await screen.findByText(/No metrics sample has been recorded/)).toBeInTheDocument();
    expect(urls).toContainEqual(expect.stringMatching(new RegExp(`/api/v1/vms/${VM_ID}/metrics$`)));
    expect(await axe(container)).toHaveNoViolations();
  });

  it('renders the newest percentages and charts the recorded history', async () => {
    const urls = mockFetch(sample, (range) =>
      historyReply(range, [point(at(0), null, 30), point(at(0, 30), 10, 31)]),
    );
    const { container } = render(<VMMetricsCard vmId={VM_ID} pollMs={60_000} />);

    expect(await screen.findByText('12.5%')).toBeInTheDocument();
    expect(screen.getByText('40.0%')).toBeInTheDocument();
    expect(screen.getByLabelText('CPU usage')).toHaveAttribute('aria-valuenow', '12.5');
    expect(JSON.parse((await screen.findByLabelText('chart data')).textContent ?? '')).toEqual([
      { time: at(0), cpu: null, memory: 30 },
      { time: at(0, 30), cpu: 10, memory: 31 },
    ]);
    expect(urls).toContainEqual(expect.stringMatching(new RegExp(`/api/v1/vms/${VM_ID}/metrics/history\\?range=1h$`)));
    expect(screen.getByRole('img', { name: 'CPU and memory usage over the last 1h' })).toBeInTheDocument();
    expect(await axe(container)).toHaveNoViolations();
  });

  it('asks for the chosen range and breaks the line where samples are missing', async () => {
    const urls = mockFetch(sample, (range) =>
      range === '24h'
        ? historyReply(range, [point(at(0), 1, 2), point(at(5), 3, 4), point(at(40), 5, 6)], 300)
        : historyReply(range, []),
    );
    render(<VMMetricsCard vmId={VM_ID} pollMs={60_000} />);
    expect(await screen.findByText('No samples were recorded in the last 1h.')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: '24h' }));

    expect(JSON.parse((await screen.findByLabelText('chart data')).textContent ?? '')).toEqual([
      { time: at(0), cpu: 1, memory: 2 },
      { time: at(5), cpu: 3, memory: 4 },
      { time: at(10), cpu: null, memory: null },
      { time: at(40), cpu: 5, memory: 6 },
    ]);
    expect(urls.some((url) => url.endsWith('/metrics/history?range=24h'))).toBe(true);
    expect(screen.getByRole('button', { name: '24h' })).toHaveAttribute('aria-pressed', 'true');
  });

  it('surfaces a metrics query failure', async () => {
    const failed = { status: 500, body: { error: 'failed to query VM metrics' } };
    mockFetch(failed, () => failed);
    render(<VMMetricsCard vmId={VM_ID} pollMs={60_000} />);

    expect(await screen.findByRole('alert')).toHaveTextContent('failed to query VM metrics');
  });

  it('keeps the newest sample when only the history fails', async () => {
    mockFetch(sample, () => ({ status: 500, body: { error: 'history unavailable' } }));
    render(<VMMetricsCard vmId={VM_ID} pollMs={60_000} />);

    expect(await screen.findByRole('alert')).toHaveTextContent('history unavailable');
    expect(screen.getByText('12.5%')).toBeInTheDocument();
  });
});
