'use client';

import * as SliderPrimitive from '@radix-ui/react-slider';

import { cn } from '@/lib/utils';

export interface LabeledSliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onValueChange: (value: number) => void;
  valueText?: string;
  className?: string;
  id?: string;
}

// LabeledSlider is the design-system slider with one thumb that carries an
// accessible name and value text (the shared Slider leaves its thumb unnamed).
export function LabeledSlider({
  label,
  value,
  min,
  max,
  step = 1,
  onValueChange,
  valueText,
  className,
  id,
}: LabeledSliderProps) {
  return (
    <SliderPrimitive.Root
      id={id}
      className={cn('relative flex w-full touch-none select-none items-center py-2', className)}
      value={[value]}
      min={min}
      max={Math.max(min, max)}
      step={step}
      onValueChange={(values) => onValueChange(values[0] ?? min)}
    >
      <SliderPrimitive.Track className="relative h-2 w-full grow overflow-hidden rounded-full bg-secondary">
        <SliderPrimitive.Range className="absolute h-full bg-primary" />
      </SliderPrimitive.Track>
      <SliderPrimitive.Thumb
        aria-label={label}
        aria-valuetext={valueText}
        className="block h-5 w-5 rounded-full border-2 border-primary bg-background ring-offset-background transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 disabled:pointer-events-none disabled:opacity-50"
      />
    </SliderPrimitive.Root>
  );
}
