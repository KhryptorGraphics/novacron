'use client';

import { useEffect, useState } from 'react';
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
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Progress } from '@/components/ui/progress';
import { getVMMetrics, type VMMetrics } from '@/lib/api/vms';

// GET /vms/{id}/metrics answers only the newest sample, so the panel polls and
// charts the samples observed while this page has been open. Nothing is
// back-filled: the line starts at the first sample this page saw.
const DEFAULT_POLL_MS = 30_000;
const MAX_POINTS = 30;

type Point = { at: string; cpu: number; memory: number };

function clampPercent(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(100, Math.max(0, value));
}

export type VMMetricsCardProps = {
  vmId: string;
  pollMs?: number;
};

export function VMMetricsCard({ vmId, pollMs = DEFAULT_POLL_MS }: VMMetricsCardProps) {
  const [sample, setSample] = useState<VMMetrics | null>(null);
  const [history, setHistory] = useState<Point[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!vmId) {
      return undefined;
    }
    let cancelled = false;
    setLoading(true);
    setSample(null);
    setHistory([]);
    setError(null);

    const load = async () => {
      try {
        const next = await getVMMetrics(vmId);
        if (cancelled) return;
        setSample(next);
        setError(null);
        if (next) {
          setHistory((current) =>
            [
              ...current,
              {
                at: new Date().toLocaleTimeString(),
                cpu: clampPercent(next.cpu_usage),
                memory: clampPercent(next.memory_usage),
              },
            ].slice(-MAX_POINTS),
          );
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : String(err));
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    };

    void load();
    const timer = setInterval(() => void load(), pollMs);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [vmId, pollMs]);

  const cpu = sample ? clampPercent(sample.cpu_usage) : 0;
  const memory = sample ? clampPercent(sample.memory_usage) : 0;

  return (
    <Card>
      <CardHeader>
        <CardTitle>Metrics</CardTitle>
        <CardDescription>
          The newest CPU and memory sample the node recorded for this guest, refreshed every{' '}
          {Math.round(pollMs / 1000)} seconds while this page is open.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {loading ? (
          <div className="flex items-center text-sm text-muted-foreground">
            <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" />
            Loading metrics…
          </div>
        ) : error ? (
          <Alert variant="destructive">
            <AlertDescription>Metrics could not be loaded: {error}</AlertDescription>
          </Alert>
        ) : !sample ? (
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
            {history.length >= 2 ? (
              <div role="img" aria-label="CPU and memory usage observed while this page has been open">
                <ResponsiveContainer width="100%" height={160}>
                  <LineChart data={history} margin={{ top: 8, right: 8, bottom: 0, left: -16 }}>
                    <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                    <XAxis dataKey="at" tick={{ fontSize: 10 }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 10 }} unit="%" />
                    <Tooltip />
                    <Line type="monotone" dataKey="cpu" name="CPU %" stroke="#2563eb" dot={false} />
                    <Line type="monotone" dataKey="memory" name="Memory %" stroke="#16a34a" dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <p className="text-xs text-muted-foreground">
                The chart appears once a second sample is recorded while this page stays open.
              </p>
            )}
          </>
        )}
      </CardContent>
    </Card>
  );
}
