'use client';

import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';

import { formatCents, type Earnings } from '@/lib/api/marketplace';

export interface EarningsChartProps {
  monthly: Earnings['monthly'];
}

// EarningsChart plots monthly gross and net marketplace earnings. The chart is
// hidden from assistive technology; a visually hidden table carries the same
// figures.
export function EarningsChart({ monthly }: EarningsChartProps) {
  if (monthly.length === 0) {
    return <p className="py-8 text-center text-sm text-muted-foreground">No earnings in the last 12 months.</p>;
  }

  const data = monthly.map((m) => ({ month: m.month, gross: m.gross_cents / 100, net: m.net_cents / 100 }));

  return (
    <div>
      <div className="h-64 w-full" aria-hidden="true">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
            <defs>
              <linearGradient id="earnings-gross" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="hsl(var(--primary))" stopOpacity={0.35} />
                <stop offset="95%" stopColor="hsl(var(--primary))" stopOpacity={0} />
              </linearGradient>
              <linearGradient id="earnings-net" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#16a34a" stopOpacity={0.35} />
                <stop offset="95%" stopColor="#16a34a" stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
            <XAxis dataKey="month" tick={{ fontSize: 12 }} />
            <YAxis tick={{ fontSize: 12 }} tickFormatter={(v: number) => `$${v}`} width={56} />
            <Tooltip formatter={(v) => `$${Number(v).toFixed(2)}`} />
            <Area
              type="monotone"
              dataKey="gross"
              name="Gross"
              stroke="hsl(var(--primary))"
              fill="url(#earnings-gross)"
            />
            <Area type="monotone" dataKey="net" name="Net" stroke="#16a34a" fill="url(#earnings-net)" />
          </AreaChart>
        </ResponsiveContainer>
      </div>
      <table className="sr-only">
        <caption>Monthly marketplace earnings</caption>
        <thead>
          <tr>
            <th scope="col">Month</th>
            <th scope="col">Gross</th>
            <th scope="col">Net</th>
          </tr>
        </thead>
        <tbody>
          {monthly.map((m) => (
            <tr key={m.month}>
              <td>{m.month}</td>
              <td>{formatCents(m.gross_cents)}</td>
              <td>{formatCents(m.net_cents)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
