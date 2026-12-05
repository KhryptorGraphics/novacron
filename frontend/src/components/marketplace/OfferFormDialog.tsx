'use client';

import { useEffect, useState, type FormEvent } from 'react';
import { Loader2 } from 'lucide-react';

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Textarea } from '@/components/ui/textarea';
import { useToast } from '@/components/ui/use-toast';
import { useCreateOffer, useUpdateOffer } from '@/lib/api/hooks/useMarketplace';
import type { MarketplaceNode, Offer, OfferUpdate } from '@/lib/api/marketplace';

const TAG_PATTERN = /^[a-z0-9-]{1,24}$/;

type FormState = {
  node_id: string;
  title: string;
  description: string;
  tags: string;
  usd_per_vcpu_hour: string;
  usd_per_gb_egress: string;
  usd_per_migration: string;
  max_vcpus: string;
  max_memory_mb: string;
  max_disk_gb: string;
};

function initial(offer: Offer | null | undefined, nodes: MarketplaceNode[]): FormState {
  return {
    node_id: offer?.node_id ?? nodes[0]?.node_id ?? '',
    title: offer?.title ?? '',
    description: offer?.description ?? '',
    tags: offer?.tags.join(', ') ?? '',
    usd_per_vcpu_hour: String(offer?.usd_per_vcpu_hour ?? ''),
    usd_per_gb_egress: String(offer?.usd_per_gb_egress ?? 0),
    usd_per_migration: String(offer?.usd_per_migration ?? 0),
    max_vcpus: String(offer?.max_vcpus ?? ''),
    max_memory_mb: String(offer?.max_memory_mb ?? ''),
    max_disk_gb: String(offer?.max_disk_gb ?? ''),
  };
}

// parseOfferForm checks the form the way the server's validateOfferInput does
// and returns either the request body or the first problem found.
export function parseOfferForm(form: FormState): { body: OfferUpdate & { node_id: string } } | { error: string } {
  const title = form.title.trim();
  if (title.length < 3 || title.length > 120) {
    return { error: 'Title must be 3 to 120 characters.' };
  }
  const tags = form.tags
    .split(',')
    .map((t) => t.trim().toLowerCase())
    .filter(Boolean);
  if (tags.length > 8) {
    return { error: 'At most 8 tags.' };
  }
  const badTag = tags.find((t) => !TAG_PATTERN.test(t));
  if (badTag) {
    return { error: `Tag "${badTag}" must be 1 to 24 characters of a-z, 0-9 or -.` };
  }
  const prices = {
    usd_per_vcpu_hour: Number(form.usd_per_vcpu_hour),
    usd_per_gb_egress: Number(form.usd_per_gb_egress || 0),
    usd_per_migration: Number(form.usd_per_migration || 0),
  };
  if (form.usd_per_vcpu_hour.trim() === '' || Object.values(prices).some((p) => !Number.isFinite(p) || p < 0)) {
    return { error: 'Prices must be numbers of 0 or more.' };
  }
  const maxima = {
    max_vcpus: Number(form.max_vcpus),
    max_memory_mb: Number(form.max_memory_mb),
    max_disk_gb: Number(form.max_disk_gb),
  };
  if (Object.values(maxima).some((m) => !Number.isInteger(m) || m <= 0)) {
    return { error: 'Maximum vCPUs, memory and disk must be whole numbers above 0.' };
  }
  return {
    body: {
      node_id: form.node_id,
      title,
      description: form.description.trim(),
      tags,
      ...prices,
      ...maxima,
    },
  };
}

export interface OfferFormDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  // offer set means edit; unset means create.
  offer?: Offer | null;
  nodes: MarketplaceNode[];
}

export function OfferFormDialog({ open, onOpenChange, offer, nodes }: OfferFormDialogProps) {
  const { toast } = useToast();
  const createOffer = useCreateOffer();
  const updateOffer = useUpdateOffer();
  const [form, setForm] = useState<FormState>(() => initial(offer, nodes));
  const [error, setError] = useState<string | null>(null);
  const editing = Boolean(offer);
  const busy = createOffer.isLoading || updateOffer.isLoading;

  useEffect(() => {
    if (open) {
      setForm(initial(offer, nodes));
      setError(null);
    }
    // Reset only when the dialog opens or switches offer, not on node refetch.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, offer]);

  const field = (key: keyof FormState) => ({
    value: form[key],
    onChange: (e: { target: { value: string } }) => setForm((prev) => ({ ...prev, [key]: e.target.value })),
  });

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!editing && !form.node_id) {
      setError('Choose a node. An admin assigns nodes to your organization.');
      return;
    }
    const parsed = parseOfferForm(form);
    if ('error' in parsed) {
      setError(parsed.error);
      return;
    }
    setError(null);
    try {
      if (offer) {
        const { node_id: _nodeId, ...body } = parsed.body;
        await updateOffer.mutateAsync({ id: offer.id, body });
        toast({ title: 'Offer updated', description: body.title });
      } else {
        await createOffer.mutateAsync(parsed.body);
        toast({ title: 'Offer created as draft', description: 'Activate it to list it in the marketplace.' });
      }
      onOpenChange(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[90vh] overflow-y-auto sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle>{editing ? 'Edit offer' : 'New offer'}</DialogTitle>
          <DialogDescription>
            {editing
              ? 'Existing orders keep the prices they were placed at.'
              : 'Offers start as drafts; activate one to list it.'}
          </DialogDescription>
        </DialogHeader>
        <form onSubmit={submit} className="space-y-4" noValidate>
          {error ? (
            <Alert variant="destructive">
              <AlertTitle>Offer not saved</AlertTitle>
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          ) : null}
          {!editing ? (
            <div className="space-y-2">
              {nodes.length === 0 ? (
                <p className="text-sm text-muted-foreground">
                  <span className="font-medium text-foreground">Node: </span>
                  no nodes are assigned to your organization yet. Ask an admin to assign one.
                </p>
              ) : (
                <Label htmlFor="offer-node">Node</Label>
              )}
              {nodes.length === 0 ? null : (
                <Select value={form.node_id} onValueChange={(node_id) => setForm((prev) => ({ ...prev, node_id }))}>
                  <SelectTrigger id="offer-node" aria-label="Node">
                    <SelectValue placeholder="Choose a node" />
                  </SelectTrigger>
                  <SelectContent>
                    {nodes.map((node) => (
                      <SelectItem key={node.node_id} value={node.node_id}>
                        {node.node_id} ({node.arch}, {node.cores} cores)
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              )}
            </div>
          ) : null}
          <div className="space-y-2">
            <Label htmlFor="offer-title">Title</Label>
            <Input id="offer-title" {...field('title')} maxLength={120} />
          </div>
          <div className="space-y-2">
            <Label htmlFor="offer-description">Description</Label>
            <Textarea id="offer-description" rows={3} {...field('description')} />
          </div>
          <div className="space-y-2">
            <Label htmlFor="offer-tags">Tags (comma separated, up to 8)</Label>
            <Input id="offer-tags" {...field('tags')} placeholder="gpu, eu-west, nvme" />
          </div>
          <fieldset className="grid gap-4 sm:grid-cols-3">
            <legend className="mb-2 text-sm font-medium">Prices (USD)</legend>
            <div className="space-y-2">
              <Label htmlFor="offer-vcpu-price">Per vCPU hour</Label>
              <Input id="offer-vcpu-price" type="number" min={0} step="0.0001" {...field('usd_per_vcpu_hour')} />
            </div>
            <div className="space-y-2">
              <Label htmlFor="offer-egress-price">Per GB egress</Label>
              <Input id="offer-egress-price" type="number" min={0} step="0.0001" {...field('usd_per_gb_egress')} />
            </div>
            <div className="space-y-2">
              <Label htmlFor="offer-migration-price">Per migration</Label>
              <Input id="offer-migration-price" type="number" min={0} step="0.01" {...field('usd_per_migration')} />
            </div>
          </fieldset>
          <fieldset className="grid gap-4 sm:grid-cols-3">
            <legend className="mb-2 text-sm font-medium">Largest order</legend>
            <div className="space-y-2">
              <Label htmlFor="offer-max-vcpus">vCPUs</Label>
              <Input id="offer-max-vcpus" type="number" min={1} step={1} {...field('max_vcpus')} />
            </div>
            <div className="space-y-2">
              <Label htmlFor="offer-max-memory">Memory (MB)</Label>
              <Input id="offer-max-memory" type="number" min={256} step={256} {...field('max_memory_mb')} />
            </div>
            <div className="space-y-2">
              <Label htmlFor="offer-max-disk">Disk (GB)</Label>
              <Input id="offer-max-disk" type="number" min={1} step={1} {...field('max_disk_gb')} />
            </div>
          </fieldset>
          <DialogFooter>
            <Button type="button" variant="outline" onClick={() => onOpenChange(false)}>
              Cancel
            </Button>
            <Button type="submit" disabled={busy}>
              {busy ? <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" /> : null}
              {editing ? 'Save offer' : 'Create offer'}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
