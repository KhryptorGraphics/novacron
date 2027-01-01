'use client';

import { useEffect, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { Loader2 } from 'lucide-react';

import { Alert, AlertDescription } from '@/components/ui/alert';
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
import { useToast } from '@/components/ui/use-toast';
import { ImageSelect } from '@/components/vm/ImageSelect';
import { fabricApi, type FabricNode } from '@/lib/api/fabric';
import {
  createVM,
  listNetworks,
  type CatalogNetwork,
  type CreatedVM,
} from '@/lib/api/vms';
import { isAdminRole, useRole } from '@/lib/roles';

// "auto" is the server's best-fit placement across the fabric; a node id is an
// explicit placement (this node's own id lands locally, a peer id dispatches).
const AUTO_PLACEMENT = 'auto';
// Radix Select reserves '' for "no selection", so "no network" needs a value.
const NO_NETWORK = '__none__';

export type CreateVMDialogProps = {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onCreated?: (vm: CreatedVM) => void;
};

type FormState = {
  name: string;
  vcpus: string;
  memoryMb: string;
  diskGb: string;
  image: string;
  nodeId: string;
  networkId: string;
  pciDevices: string;
};

const INITIAL_FORM: FormState = {
  name: '',
  vcpus: '2',
  memoryMb: '2048',
  diskGb: '20',
  image: '',
  nodeId: AUTO_PLACEMENT,
  networkId: NO_NETWORK,
  pciDevices: '',
};

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function parsePositiveInt(value: string): number | null {
  const trimmed = value.trim();
  if (!/^\d+$/.test(trimmed)) {
    return null;
  }
  const parsed = Number(trimmed);
  return Number.isSafeInteger(parsed) ? parsed : null;
}

export function CreateVMDialog({ open, onOpenChange, onCreated }: CreateVMDialogProps) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  // Only admins may pass host devices through; the server answers 403 otherwise.
  const isAdmin = useRole(isAdminRole) === true;
  const [form, setForm] = useState<FormState>(INITIAL_FORM);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const [nodes, setNodes] = useState<FabricNode[]>([]);
  const [nodesLoading, setNodesLoading] = useState(false);
  const [nodesError, setNodesError] = useState<string | null>(null);
  const [networks, setNetworks] = useState<CatalogNetwork[]>([]);
  const [networksError, setNetworksError] = useState<string | null>(null);

  // Each opening starts from a clean form and re-reads the placement and
  // network catalogs; a stale catalog would offer a node that left the fabric.
  useEffect(() => {
    if (!open) {
      return undefined;
    }
    let cancelled = false;
    setForm(INITIAL_FORM);
    setError(null);

    setNodesLoading(true);
    setNodesError(null);
    fabricApi
      .listNodes()
      .then((next) => {
        if (!cancelled) setNodes(next);
      })
      .catch((err: unknown) => {
        if (!cancelled) setNodesError(errorText(err));
      })
      .finally(() => {
        if (!cancelled) setNodesLoading(false);
      });

    setNetworksError(null);
    listNetworks()
      .then((next) => {
        if (!cancelled) setNetworks(next);
      })
      .catch((err: unknown) => {
        if (!cancelled) setNetworksError(errorText(err));
      });

    return () => {
      cancelled = true;
    };
  }, [open]);

  const update = <K extends keyof FormState>(key: K, value: FormState[K]) =>
    setForm((current) => ({ ...current, [key]: value }));

  const submit = async () => {
    setError(null);
    const name = form.name.trim();
    if (!name) {
      setError('A name is required.');
      return;
    }
    const vcpus = parsePositiveInt(form.vcpus);
    if (vcpus === null || vcpus < 1 || vcpus > 256) {
      setError('vCPUs must be a whole number between 1 and 256.');
      return;
    }
    const memoryMb = parsePositiveInt(form.memoryMb);
    if (memoryMb === null || memoryMb < 128) {
      setError('Memory must be at least 128 MB.');
      return;
    }
    const diskGb = parsePositiveInt(form.diskGb);
    if (diskGb === null || diskGb < 1) {
      setError('Disk size must be at least 1 GB.');
      return;
    }
    // A catalog network lives on this node only, so the server forces local
    // placement; sending a peer node id with it would be a 400.
    const networkId = form.networkId === NO_NETWORK ? '' : form.networkId;
    const nodeId = networkId !== '' ? '' : form.nodeId === AUTO_PLACEMENT ? '' : form.nodeId;
    const pciDevices = form.pciDevices.split(/[\s,]+/).filter(Boolean);

    setSubmitting(true);
    try {
      const vm = await createVM({
        name,
        vcpus,
        memory_mb: memoryMb,
        disk_size_gb: diskGb,
        ...(form.image ? { image: form.image } : {}),
        ...(nodeId ? { node_id: nodeId } : {}),
        ...(networkId ? { network_id: networkId } : {}),
        ...(pciDevices.length ? { pci_devices: pciDevices } : {}),
      });
      toast({
        title: 'VM created',
        description: `${vm.name ?? name} is ${vm.state ?? 'provisioning'}${vm.placed_on ? ` on ${vm.placed_on}` : ''}.`,
      });
      await queryClient.invalidateQueries({ queryKey: ['vms'] });
      onCreated?.(vm);
      onOpenChange(false);
    } catch (err) {
      setError(errorText(err));
    } finally {
      setSubmitting(false);
    }
  };

  const networkForcedLocal = form.networkId !== NO_NETWORK;
  const imageNodeId = form.nodeId === AUTO_PLACEMENT ? '' : form.nodeId;
  const imageNodeLabel =
    form.nodeId === AUTO_PLACEMENT ? 'this node (the node that ends up hosting the guest)' : form.nodeId;

  return (
    <Dialog open={open} onOpenChange={(next) => !submitting && onOpenChange(next)}>
      <DialogContent className="max-h-[90vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Create virtual machine</DialogTitle>
          <DialogDescription>
            A KVM guest is built from a boot image in the hosting node&apos;s images directory. Leaving the
            image blank creates a blank disk.
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-4">
          <div className="space-y-2">
            <Label htmlFor="create-vm-name">Name</Label>
            <Input
              id="create-vm-name"
              value={form.name}
              onChange={(event) => update('name', event.target.value)}
              placeholder="web-01"
              autoComplete="off"
            />
          </div>

          <div className="space-y-2">
            <Label htmlFor="create-vm-node">Placement</Label>
            <Select
              value={form.nodeId}
              onValueChange={(next) => update('nodeId', next)}
              disabled={networkForcedLocal}
            >
              <SelectTrigger id="create-vm-node" aria-describedby="create-vm-node-help">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={AUTO_PLACEMENT}>Automatic (best fit across the fabric)</SelectItem>
                {nodes.map((node) => (
                  <SelectItem key={node.node_id} value={node.node_id}>
                    {node.node_id} ({node.arch}, {node.storage_free_gb} GB free
                    {node.reachable ? '' : ', unreachable'})
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <p id="create-vm-node-help" className="text-xs text-muted-foreground">
              {networkForcedLocal
                ? 'A catalog network is attached, so the guest is placed on this node.'
                : 'Automatic placement picks the node with the most free capacity. An explicit node builds the guest there.'}
            </p>
            {nodesLoading ? (
              <p className="text-xs text-muted-foreground">
                <Loader2 className="mr-1 inline h-3 w-3 animate-spin" aria-hidden="true" />
                Loading fabric nodes…
              </p>
            ) : nodesError ? (
              <p className="text-xs text-destructive">Fabric nodes could not be listed: {nodesError}</p>
            ) : null}
          </div>

          <ImageSelect
            id="create-vm-image"
            nodeId={imageNodeId}
            nodeLabel={imageNodeLabel}
            value={form.image}
            onChange={(image) => update('image', image)}
          />

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div className="space-y-2">
              <Label htmlFor="create-vm-vcpus">vCPUs</Label>
              <Input
                id="create-vm-vcpus"
                type="number"
                min={1}
                max={256}
                value={form.vcpus}
                onChange={(event) => update('vcpus', event.target.value)}
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="create-vm-memory">Memory (MB)</Label>
              <Input
                id="create-vm-memory"
                type="number"
                min={128}
                step={128}
                value={form.memoryMb}
                onChange={(event) => update('memoryMb', event.target.value)}
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="create-vm-disk">Disk (GB)</Label>
              <Input
                id="create-vm-disk"
                type="number"
                min={1}
                value={form.diskGb}
                onChange={(event) => update('diskGb', event.target.value)}
              />
            </div>
          </div>

          <div className="space-y-2">
            <Label htmlFor="create-vm-network">Catalog network</Label>
            <Select value={form.networkId} onValueChange={(next) => update('networkId', next)}>
              <SelectTrigger id="create-vm-network" aria-describedby="create-vm-network-help">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={NO_NETWORK}>No catalog network</SelectItem>
                {networks.map((network) => (
                  <SelectItem key={network.id} value={network.id}>
                    {network.name}
                    {network.cidr ? ` (${network.cidr})` : ''}
                    {network.shared ? ' — shared' : ''}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <p id="create-vm-network-help" className="text-xs text-muted-foreground">
              {networksError
                ? `Networks could not be listed: ${networksError}`
                : 'Optional. Attaching a catalog network bridges the primary NIC and forces local placement.'}
            </p>
          </div>

          {isAdmin ? (
            <div className="space-y-2">
              <Label htmlFor="create-vm-pci">PCI devices (passthrough)</Label>
              <Input
                id="create-vm-pci"
                aria-describedby="create-vm-pci-help"
                value={form.pciDevices}
                onChange={(event) => update('pciDevices', event.target.value)}
                placeholder="0000:01:00.0, 0000:01:00.1"
                autoComplete="off"
              />
              <p id="create-vm-pci-help" className="text-xs text-muted-foreground">
                Optional. Bus addresses of host devices handed to the guest; each must be in the hosting
                node&apos;s NOVACRON_PCI_ALLOWLIST. With automatic placement the guest is built on this node.
              </p>
            </div>
          ) : null}

          {error ? (
            <Alert variant="destructive">
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          ) : null}
        </div>

        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)} disabled={submitting}>
            Cancel
          </Button>
          <Button onClick={() => void submit()} disabled={submitting}>
            {submitting ? <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" /> : null}
            Create
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
