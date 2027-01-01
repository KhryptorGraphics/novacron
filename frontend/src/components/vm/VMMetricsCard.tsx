'use client';

import { useCallback, useEffect, useState } from 'react';
import { Loader2 } from 'lucide-react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

import { Alert, AlertDescription } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Progress } from '@/components/ui/progress';
import {
  getVMMetrics,
  getVMMetricsHistory,
  type VMMetricsHistory,
  type VMMetricsRange,
} from '@/lib/api/vms';

// The bars show the newest sample (GET /vms/{id}/metrics) and the chart the
// node's recorded history (GET /vms/{id}/metrics/history); both are polled.
const DEFAULT_POLL_MS = 30_000;
const RANGES: VMMetricsRange[] = ['1h', '6h', '24h', '7d'];

function clampPercent(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(100, Math.max(0, value));
}

// Loads now and every pollMs. data stays undefined until the current load
// first answers.
function usePolled<T>(load: () => Promise<T>, pollMs: number) {
  const [data, setData] = useState<T>();
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setData(undefined);
    setError(null);
    const run = async () => {
      try {
        const next = await load();
        if (cancelled) return;
        setData(next);
        setError(null);
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
      }
    };
    void run();
    const timer = setInterval(() => void run(), pollMs);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [load, pollMs]);

  return { data, error };
}

// One entry per bin, plus an empty one where bins are missing (the guest was off
// or unsampled) so the lines break there instead of bridging the gap.
function chartPoints({ points, step_seconds }: VMMetricsHistory) {
  const data: { time: number; cpu: number | null; memory: number | null }[] = [];
  for (const point of points) {
    const time = Date.parse(point.timestamp);
    const previous = data[data.length - 1];
    if (previous && time - previous.time > step_seconds * 2500) {
      data.push({ time: previous.time + step_seconds * 1000, cpu: null, memory: null });
    }
    data.push({
      time,
      cpu: point.cpu_usage === null ? null : clampPercent(point.cpu_usage),
      memory: point.memory_usage === null ? null : clampPercent(point.memory_usage),
    });
  }
  return data;
}

const loading = (
  <div className="flex items-center text-sm text-muted-foreground">
    <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" />
    Loading metrics…
  </div>
);

function HistoryChart({ history, range }: { history: VMMetricsHistory; range: VMMetricsRange }) {
  if (history.points.length === 0) {
    return <p className="text-sm text-muted-foreground">No samples were recorded in the last {range}.</p>;
  }
  return (
    <div role="img" aria-label={`CPU and memory usage over the last ${range}`}>
      <ResponsiveContainer width="100%" height={160}>
        <LineChart data={chartPoints(history)} margin={{ top: 8, right: 8, bottom: 0, left: -16 }}>
          <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
          <XAxis
            dataKey="time"
            type="number"
            domain={['dataMin', 'dataMax']}
            tickFormatter={(time: number) =>
              range === '7d'
                ? new Date(time).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
                : new Date(time).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })
            }
            tick={{ fontSize: 10 }}
          />
          <YAxis domain={[0, 100]} tick={{ fontSize: 10 }} unit="%" />
          <Tooltip
            labelFormatter={(time) => new Date(Number(time)).toLocaleString()}
            formatter={(value) => `${Number(value).toFixed(1)}%`}
          />
          <Line type="monotone" dataKey="cpu" name="CPU" stroke="#2563eb" dot={{ r: 1 }} isAnimationActive={false} />
          <Line type="monotone" dataKey="memory" name="Memory" stroke="#16a34a" dot={{ r: 1 }} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export type VMMetricsCardProps = {
  vmId: string;
  pollMs?: number;
};

export function VMMetricsCard({ vmId, pollMs = DEFAULT_POLL_MS }: VMMetricsCardProps) {
  const [range, setRange] = useState<VMMetricsRange>('1h');
  const loadLatest = useCallback(() => getVMMetrics(vmId), [vmId]);
  const loadHistory = useCallback(() => getVMMetricsHistory(vmId, range), [vmId, range]);
  const latest = usePolled(loadLatest, pollMs);
  const history = usePolled(loadHistory, pollMs);

  const sample = latest.data;
  const cpu = sample ? clampPercent(sample.cpu_usage) : 0;
  const memory = sample ? clampPercent(sample.memory_usage) : 0;

  return (
    <Card>
      <CardHeader>
        <CardTitle>Metrics</CardTitle>
        <CardDescription>
          CPU and memory use the node recorded for this guest: the newest sample, and its history
          averaged over the chosen range. Refreshed every {Math.round(pollMs / 1000)} seconds while
          this page is open.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {latest.error ? (
          <Alert variant="destructive">
            <AlertDescription>Metrics could not be loaded: {latest.error}</AlertDescription>
          </Alert>
        ) : sample === undefined ? (
          loading
        ) : sample === null ? (
          <p className="text-sm text-muted-foreground">
            No metrics sample has been recorded for this VM yet. The node writes one while the guest runs.
          </p>
        ) : (
          <>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div className="space-y-2">
                <div className="flex items-baseline justify-between text-sm">
                  <span className="text-muted-foreground">CPU</span>
                  <span className="font-medium">{cpu.toFixed(1)}%</span>
                </div>
                <Progress value={cpu} aria-label="CPU usage" />
              </div>
              <div className="space-y-2">
                <div className="flex items-baseline justify-between text-sm">
                  <span className="text-muted-foreground">Memory</span>
                  <span className="font-medium">{memory.toFixed(1)}%</span>
                </div>
                <Progress value={memory} aria-label="Memory usage" />
              </div>
            </div>
            <div className="space-y-2">
              <div role="group" aria-label="History range" className="flex gap-1">
                {RANGES.map((value) => (
                  <Button
                    key={value}
                    type="button"
                    size="sm"
                    variant={value === range ? 'default' : 'outline'}
                    aria-pressed={value === range}
                    onClick={() => setRange(value)}
                  >
                    {value}
                  </Button>
                ))}
              </div>
              {history.error ? (
                <Alert variant="destructive">
                  <AlertDescription>Metrics history could not be loaded: {history.error}</AlertDescription>
                </Alert>
              ) : history.data === undefined || history.data.range !== range ? (
                loading
              ) : (
                <HistoryChart history={history.data} range={range} />
              )}
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}
