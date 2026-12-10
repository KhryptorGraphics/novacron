'use client';

import { AlertCircle, Ban, CheckCircle2, Info, XCircle } from 'lucide-react';

export function severityClass(severity: string): string {
  switch (severity) {
    case 'critical':
      return 'text-red-600 bg-red-100';
    case 'high':
      return 'text-orange-600 bg-orange-100';
    case 'medium':
      return 'text-yellow-600 bg-yellow-100';
    case 'low':
      return 'text-green-600 bg-green-100';
    case 'info':
      return 'text-blue-600 bg-blue-100';
    default:
      return 'text-gray-600 bg-gray-100';
  }
}

export function StatusIcon({ status }: { status: string }) {
  switch (status) {
    case 'compliant':
    case 'success':
    case 'resolved':
      return <CheckCircle2 className="h-4 w-4 text-green-500" aria-hidden="true" />;
    case 'non-compliant':
    case 'failure':
    case 'failed':
      return <XCircle className="h-4 w-4 text-red-500" aria-hidden="true" />;
    case 'partial':
    case 'investigating':
      return <AlertCircle className="h-4 w-4 text-yellow-500" aria-hidden="true" />;
    case 'blocked':
      return <Ban className="h-4 w-4 text-orange-500" aria-hidden="true" />;
    default:
      return <Info className="h-4 w-4 text-gray-500" aria-hidden="true" />;
  }
}

export function formatTimestamp(value: string | undefined): string {
  if (!value) return 'unknown';
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? value : parsed.toLocaleString();
}
