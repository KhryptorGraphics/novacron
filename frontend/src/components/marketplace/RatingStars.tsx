'use client';

import { useRef, type KeyboardEvent } from 'react';
import { Star } from 'lucide-react';

import { cn } from '@/lib/utils';

const STARS = [1, 2, 3, 4, 5] as const;

export interface RatingStarsProps {
  value: number;
  // With onChange the stars become a radio group the user can set.
  onChange?: (value: number) => void;
  count?: number;
  label?: string;
  size?: 'sm' | 'md';
  className?: string;
}

function starLabel(n: number): string {
  return `${n} ${n === 1 ? 'star' : 'stars'}`;
}

// RatingStars shows a 1..5 rating. Read-only it is one image with a text
// alternative; with onChange it is a keyboard-operable radio group (arrow keys
// move the selection, Home/End jump to 1/5).
export function RatingStars({ value, onChange, count, label = 'Rating', size = 'sm', className }: RatingStarsProps) {
  const refs = useRef<(HTMLButtonElement | null)[]>([]);
  const iconSize = size === 'md' ? 'h-6 w-6' : 'h-4 w-4';
  const rounded = Math.round(value);

  if (!onChange) {
    const summary =
      count === 0
        ? 'No ratings yet'
        : `Rated ${value.toFixed(1)} out of 5${typeof count === 'number' ? ` from ${count} ${count === 1 ? 'review' : 'reviews'}` : ''}`;
    return (
      <div className={cn('flex items-center gap-1', className)}>
        <span role="img" aria-label={summary} className="flex items-center">
          {STARS.map((n) => (
            <Star
              key={n}
              aria-hidden="true"
              className={cn(iconSize, n <= rounded ? 'fill-yellow-400 text-yellow-400' : 'text-muted-foreground')}
            />
          ))}
        </span>
        {typeof count === 'number' ? (
          <span className="text-xs text-muted-foreground" aria-hidden="true">
            ({count})
          </span>
        ) : null}
      </div>
    );
  }

  const select = (n: number) => {
    const next = Math.min(5, Math.max(1, n));
    onChange(next);
    refs.current[next - 1]?.focus();
  };

  const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>, n: number) => {
    switch (event.key) {
      case 'ArrowRight':
      case 'ArrowUp':
        event.preventDefault();
        select(n + 1);
        break;
      case 'ArrowLeft':
      case 'ArrowDown':
        event.preventDefault();
        select(n - 1);
        break;
      case 'Home':
        event.preventDefault();
        select(1);
        break;
      case 'End':
        event.preventDefault();
        select(5);
        break;
      default:
        break;
    }
  };

  // Roving tab index: the selected star (or the first when none is) is the
  // group's single tab stop.
  const focusable = rounded >= 1 && rounded <= 5 ? rounded : 1;

  return (
    <div role="radiogroup" aria-label={label} className={cn('flex items-center gap-1', className)}>
      {STARS.map((n) => (
        <button
          key={n}
          ref={(el) => {
            refs.current[n - 1] = el;
          }}
          type="button"
          role="radio"
          aria-checked={n === rounded}
          aria-label={starLabel(n)}
          tabIndex={n === focusable ? 0 : -1}
          onClick={() => select(n)}
          onKeyDown={(event) => onKeyDown(event, n)}
          className="rounded-sm p-0.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
        >
          <Star
            aria-hidden="true"
            className={cn(iconSize, n <= rounded ? 'fill-yellow-400 text-yellow-400' : 'text-muted-foreground')}
          />
        </button>
      ))}
    </div>
  );
}
