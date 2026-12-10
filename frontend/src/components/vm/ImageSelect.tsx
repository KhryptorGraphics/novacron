'use client';

import { Loader2 } from 'lucide-react';

import { Label } from '@/components/ui/label';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { formatImageSize, useNodeImages } from '@/lib/api/images';

// Radix Select reserves '' for "no selection", so the blank-disk choice needs
// its own value; it maps back to '' (the server's "no image").
const BLANK_DISK = '__blank__';

export interface ImageSelectProps {
  id: string;
  nodeId: string;
  value: string;
  onChange: (image: string) => void;
  enabled?: boolean;
  // Human name for the node in the help text; the empty node id means "this
  // node" (GET /api/images with no node_id).
  nodeLabel?: string;
}

// ImageSelect lists the disk images in one node's image directory. A VM's
// image is the bare file name; the empty choice creates a blank disk.
export function ImageSelect({ id, nodeId, value, onChange, enabled = true, nodeLabel }: ImageSelectProps) {
  const { data: images = [], isPending: isLoading, error } = useNodeImages(nodeId, enabled);
  const helpId = `${id}-help`;
  const where = nodeLabel ?? (nodeId || 'this node');

  let help: string;
  if (isLoading) {
    help = `Loading images on ${where}…`;
  } else if (error) {
    help = `Images on ${where} could not be listed: ${error instanceof Error ? error.message : String(error)}`;
  } else if (images.length === 0) {
    help = `No disk images on ${where}; the guest gets a blank disk.`;
  } else {
    help = `${images.length} image${images.length === 1 ? '' : 's'} on ${where}.`;
  }

  return (
    <div className="space-y-2">
      <Label htmlFor={id}>Image</Label>
      <Select
        value={value === '' ? BLANK_DISK : value}
        onValueChange={(next) => onChange(next === BLANK_DISK ? '' : next)}
        disabled={isLoading}
      >
        <SelectTrigger id={id} aria-describedby={helpId}>
          <SelectValue placeholder="Blank disk" />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value={BLANK_DISK}>Blank disk</SelectItem>
          {images.map((image) => (
            <SelectItem key={image.name} value={image.name}>
              {image.name}
              {image.format || image.size_bytes
                ? ` (${[image.format, formatImageSize(image.size_bytes)].filter(Boolean).join(', ')})`
                : ''}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      <p id={helpId} className={error ? 'text-xs text-destructive' : 'text-xs text-muted-foreground'}>
        {isLoading ? <Loader2 className="mr-1 inline h-3 w-3 animate-spin" aria-hidden="true" /> : null}
        {help}
      </p>
    </div>
  );
}
