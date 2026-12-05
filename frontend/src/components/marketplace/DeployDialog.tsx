'use client';

import { useEffect, useState, type FormEvent } from 'react';
import { useRouter } from 'next/navigation';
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
import { useToast } from '@/components/ui/use-toast';
import { LabeledSlider } from '@/components/marketplace/LabeledSlider';
import { useCreateOrder } from '@/lib/api/hooks/useMarketplace';
import { formatMemory, formatPrice, type Offer } from '@/lib/api/marketplace';

const MEMORY_STEP_MB = 256;

export interface DeployDialogProps {
  offer: Offer | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

function defaults(offer: Offer | null) {
  const memMax = offer?.max_memory_mb ?? MEMORY_STEP_MB;
  return {
    name: '',
    vcpus: 1,
    memoryMb: Math.min(memMax, 1024),
    diskGb: Math.min(offer?.max_disk_gb ?? 10, 10),
    image: '',
  };
}

// DeployDialog places an order for a KVM guest on the offer's node and, on
// success, routes to the buyer's orders.
export function DeployDialog({ offer, open, onOpenChange }: DeployDialogProps) {
  const router = useRouter();
  const { toast } = useToast();
  const createOrder = useCreateOrder();
  const [form, setForm] = useState(() => defaults(offer));
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (open) {
      setForm(defaults(offer));
      setError(null);
    }
  }, [open, offer]);

  if (!offer) {
    return null;
  }

  const memMin = Math.min(MEMORY_STEP_MB, offer.max_memory_mb);
  const hourly = form.vcpus * offer.usd_per_vcpu_hour;
  const nameValid = form.name.trim().length > 0;
  const diskValid = Number.isInteger(form.diskGb) && form.diskGb >= 1 && form.diskGb <= offer.max_disk_gb;

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!nameValid || !diskValid) {
      setError(!nameValid ? 'Name is required.' : `Disk must be between 1 and ${offer.max_disk_gb} GB.`);
      return;
    }
    setError(null);
    try {
      const order = await createOrder.mutateAsync({
        offer_id: offer.id,
        name: form.name.trim(),
        vcpus: form.vcpus,
        memory_mb: form.memoryMb,
        disk_size_gb: form.diskGb,
        image: form.image.trim(),
      });
      toast({ title: 'Order placed', description: `${order.name} is ${order.status} on ${order.node_id}.` });
      onOpenChange(false);
      router.push('/marketplace/orders');
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>Deploy on {offer.title}</DialogTitle>
          <DialogDescription>
            A KVM guest on node {offer.node_id}, billed at this offer&apos;s prices while it exists.
          </DialogDescription>
        </DialogHeader>
        <form onSubmit={submit} className="space-y-4" noValidate>
          {error ? (
            <Alert variant="destructive">
              <AlertTitle>Order not placed</AlertTitle>
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          ) : null}
          <div className="space-y-2">
            <Label htmlFor="deploy-name">Name</Label>
            <Input
              id="deploy-name"
              value={form.name}
              onChange={(e) => setForm({ ...form, name: e.target.value })}
              placeholder="my-guest"
              required
            />
          </div>
          <div className="space-y-2">
            <div className="flex justify-between text-sm">
              <span className="font-medium">vCPUs</span>
              <span className="text-muted-foreground">
                {form.vcpus} of {offer.max_vcpus}
              </span>
            </div>
            <LabeledSlider
              label="vCPUs"
              value={form.vcpus}
              min={1}
              max={offer.max_vcpus}
              onValueChange={(vcpus) => setForm({ ...form, vcpus })}
            />
          </div>
          <div className="space-y-2">
            <div className="flex justify-between text-sm">
              <span className="font-medium">Memory</span>
              <span className="text-muted-foreground">
                {formatMemory(form.memoryMb)} of {formatMemory(offer.max_memory_mb)}
              </span>
            </div>
            <LabeledSlider
              label="Memory"
              value={form.memoryMb}
              min={memMin}
              max={offer.max_memory_mb}
              step={MEMORY_STEP_MB}
              valueText={formatMemory(form.memoryMb)}
              onValueChange={(memoryMb) => setForm({ ...form, memoryMb })}
            />
          </div>
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="space-y-2">
              <Label htmlFor="deploy-disk">Disk (GB, max {offer.max_disk_gb})</Label>
              <Input
                id="deploy-disk"
                type="number"
                min={1}
                max={offer.max_disk_gb}
                value={Number.isFinite(form.diskGb) ? form.diskGb : ''}
                onChange={(e) => setForm({ ...form, diskGb: Number.parseInt(e.target.value, 10) })}
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="deploy-image">Image</Label>
              <Input
                id="deploy-image"
                value={form.image}
                onChange={(e) => setForm({ ...form, image: e.target.value })}
                placeholder="path or URL of a disk image"
              />
            </div>
          </div>
          <p className="rounded-lg border bg-muted/40 p-3 text-sm">
            Estimated compute: <span className="font-semibold">{formatPrice(hourly)} / hour</span>
            <span className="block text-xs text-muted-foreground">
              Egress {formatPrice(offer.usd_per_gb_egress)} / GB and migrations {formatPrice(offer.usd_per_migration)}{' '}
              each are billed as used.
            </span>
          </p>
          <DialogFooter>
            <Button type="button" variant="outline" onClick={() => onOpenChange(false)}>
              Cancel
            </Button>
            <Button type="submit" disabled={createOrder.isLoading}>
              {createOrder.isLoading ? <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" /> : null}
              Place order
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
