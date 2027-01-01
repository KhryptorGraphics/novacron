export function clampPercent(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(100, Math.max(0, value));
}

export type VMChartPoint = { time: number; cpu: number | null; memory: number | null };

// One entry per bin, plus an empty one where bins are missing (the guest was off
// or unsampled) so the lines break there instead of bridging the gap.
export function vmHistoryChartPoints(history: {
  points: { timestamp: string; cpu_usage: number | null; memory_usage: number | null }[];
  step_seconds: number;
}): VMChartPoint[] {
  const { points, step_seconds } = history;
  const data: VMChartPoint[] = [];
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
