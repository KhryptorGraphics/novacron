'use client';

import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link2, Loader2, Network, Plus, Trash2 } from 'lucide-react';

import AuthGuard from '@/components/auth/AuthGuard';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { useToast } from '@/components/ui/use-toast';
import { useAuth } from '@/hooks/useAuth';
import { networkApi, type CanonicalNetwork, type CanonicalVmInterface, type CreateNetworkPayload } from '@/lib/api/networks';
import { useVMs } from '@/lib/api/hooks/useVMs';

type InterfaceMap = Record<string, CanonicalVmInterface[]>;

// Numeric fields stay strings while editing so an empty box means "omit".
const emptyNetworkForm = {
  name: '',
  cidr: '',
  gateway: '',
  vlanId: '',
  mtu: '',
};

// Mirrors the server's name rule (POST /networks rejects anything else).
const NETWORK_NAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$/;

/** Builds the POST /networks body; returns an error message for fields the server would reject. */
function networkPayload(form: typeof emptyNetworkForm): CreateNetworkPayload | string {
  const name = form.name.trim();
  if (!NETWORK_NAME_PATTERN.test(name)) {
    return "Name must be 1-63 letters, digits, '.', '_' or '-', starting with a letter or digit.";
  }
  const payload: CreateNetworkPayload = { name, cidr: form.cidr.trim() };
  if (form.gateway.trim()) {
    payload.gateway = form.gateway.trim();
  }
  if (form.vlanId.trim()) {
    const vlan = Number(form.vlanId);
    if (!Number.isInteger(vlan) || vlan < 1 || vlan > 4094) {
      return 'VLAN ID must be a whole number between 1 and 4094.';
    }
    payload.vlan_id = vlan;
  }
  if (form.mtu.trim()) {
    const mtu = Number(form.mtu);
    if (!Number.isInteger(mtu) || mtu < 576 || mtu > 9000) {
      return 'MTU must be a whole number between 576 and 9000.';
    }
    payload.mtu = mtu;
  }
  return payload;
}

const emptyInterfaceForm = {
  vmId: '',
  networkId: '',
  name: '',
  macAddress: '',
  ipAddress: '',
};

export default function NetworkPage() {
  const { toast } = useToast();
  const { user } = useAuth();
  const userRoles = new Set([user?.role, ...(user?.roles || [])].filter(Boolean));
  const canManageNetworks = userRoles.has('admin') || userRoles.has('super-admin');
  const [networks, setNetworks] = useState<CanonicalNetwork[]>([]);
  const [interfacesByVm, setInterfacesByVm] = useState<InterfaceMap>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [networkDialogOpen, setNetworkDialogOpen] = useState(false);
  const [interfaceDialogOpen, setInterfaceDialogOpen] = useState(false);
  const [networkForm, setNetworkForm] = useState(emptyNetworkForm);
  const [interfaceForm, setInterfaceForm] = useState(emptyInterfaceForm);
  const [saving, setSaving] = useState(false);
  const { items: vms } = useVMs({ limit: 50 });

  // Key the reload on the VM ids, not the array: useVMs returns a new array
  // each render, and the same count can hide a different set of VMs.
  const vmIdsKey = vms.map((vm) => vm.id).join(',');

  const loadNetworkState = useCallback(async () => {
    const vmIds = vmIdsKey ? vmIdsKey.split(',') : [];
    setLoading(true);
    setError(null);

    try {
      const networkList = await networkApi.listNetworks();
      setNetworks(networkList);

      if (vmIds.length > 0) {
        const interfaceEntries = await Promise.all(
          vmIds.map(async (vmId) => {
            try {
              return [vmId, await networkApi.listVmInterfaces(vmId)] as const;
            } catch {
              return [vmId, []] as const;
            }
          }),
        );

        setInterfacesByVm(Object.fromEntries(interfaceEntries));
      } else {
        setInterfacesByVm({});
      }
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : 'Failed to load canonical network inventory.');
      setNetworks([]);
      setInterfacesByVm({});
    } finally {
      setLoading(false);
    }
  }, [vmIdsKey]);

  useEffect(() => {
    void loadNetworkState();
  }, [loadNetworkState]);

  const stats = useMemo(() => {
    const interfaceCount = Object.values(interfacesByVm).reduce((sum, current) => sum + current.length, 0);
    // Utilized: VMs joined it when created (vm_count) or a record names it.
    const utilized = new Set([
      ...networks.filter((entry) => entry.vm_count > 0).map((entry) => entry.id),
      ...Object.values(interfacesByVm)
        .flat()
        .map((entry) => entry.network_id)
        .filter(Boolean),
    ]);

    return {
      totalNetworks: networks.length,
      attachedVMs: networks.reduce((sum, entry) => sum + entry.vm_count, 0),
      totalInterfaces: interfaceCount,
      utilizedNetworks: utilized.size,
    };
  }, [interfacesByVm, networks]);

  const createNetwork = async () => {
    const payload = networkPayload(networkForm);
    if (typeof payload === 'string') {
      toast({ title: 'Invalid network', description: payload, variant: 'destructive' });
      return;
    }
    setSaving(true);
    try {
      const createdNetwork = await networkApi.createNetwork(payload);
      setNetworks((current) => [createdNetwork, ...current]);
      setNetworkForm(emptyNetworkForm);
      setNetworkDialogOpen(false);
      toast({
        title: 'Network created',
        description: `${createdNetwork.name} is provisioned as bridge ${createdNetwork.bridge}.`,
      });
    } catch (createError) {
      toast({
        title: 'Network creation failed',
        description: createError instanceof Error ? createError.message : 'Failed to create network.',
        variant: 'destructive',
      });
    } finally {
      setSaving(false);
    }
  };

  const deleteNetwork = async (selectedNetwork: CanonicalNetwork) => {
    if (!window.confirm(`Delete network ${selectedNetwork.name}?`)) {
      return;
    }

    try {
      await networkApi.deleteNetwork(selectedNetwork.id);
      setNetworks((current) => current.filter((entry) => entry.id !== selectedNetwork.id));
      toast({
        title: 'Network deleted',
        description: `${selectedNetwork.name} and its bridge ${selectedNetwork.bridge} were removed.`,
      });
    } catch (deleteError) {
      toast({
        title: 'Network deletion failed',
        description: deleteError instanceof Error ? deleteError.message : 'Failed to delete network.',
        variant: 'destructive',
      });
    }
  };

  const attachInterface = async () => {
    setSaving(true);
    try {
      const attachedInterface = await networkApi.attachVmInterface(interfaceForm.vmId, {
        network_id: interfaceForm.networkId || undefined,
        name: interfaceForm.name,
        mac_address: interfaceForm.macAddress,
        ip_address: interfaceForm.ipAddress || undefined,
      });

      setInterfacesByVm((current) => ({
        ...current,
        [interfaceForm.vmId]: [...(current[interfaceForm.vmId] || []), attachedInterface],
      }));
      setInterfaceForm(emptyInterfaceForm);
      setInterfaceDialogOpen(false);
      toast({
        title: 'Interface recorded',
        description: `${attachedInterface.name} was recorded; the guest is unchanged.`,
      });
    } catch (attachError) {
      toast({
        title: 'Interface could not be recorded',
        description: attachError instanceof Error ? attachError.message : 'Failed to record interface.',
        variant: 'destructive',
      });
    } finally {
      setSaving(false);
    }
  };

  const deleteInterface = async (vmId: string, entry: CanonicalVmInterface) => {
    if (!window.confirm(`Remove the record of interface ${entry.name} on VM ${vmId}?`)) {
      return;
    }

    try {
      await networkApi.deleteVmInterface(vmId, entry.id);
      setInterfacesByVm((current) => ({
        ...current,
        [vmId]: (current[vmId] || []).filter((candidate) => candidate.id !== entry.id),
      }));
      toast({
        title: 'Interface record removed',
        description: `${entry.name} of VM ${vmId} is no longer recorded.`,
      });
    } catch (deleteError) {
      toast({
        title: 'Interface record not removed',
        description: deleteError instanceof Error ? deleteError.message : 'Failed to remove interface record.',
        variant: 'destructive',
      });
    }
  };

  const recordedNetwork = (entry: CanonicalVmInterface) => {
    if (!entry.bridge_name) return 'none';
    const network = networks.find((candidate) => candidate.id === entry.network_id);
    return network ? `${network.name} (${entry.bridge_name})` : entry.bridge_name;
  };

  return (
    <AuthGuard>
      <div className="container mx-auto space-y-6 p-6">
        <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          <div>
            <h1 className="text-3xl font-bold tracking-tight">Network</h1>
            <p className="text-muted-foreground">
              Canonical network inventory and VM interface management backed by `/api/v1/networks*`. Each network is a
              host bridge that new VMs can be attached to.
            </p>
          </div>
          <div className="flex gap-2">
            <Button variant="outline" onClick={() => setInterfaceDialogOpen(true)}>
              <Link2 className="mr-2 h-4 w-4" />
              Record Interface
            </Button>
            {canManageNetworks ? (
              <Button onClick={() => setNetworkDialogOpen(true)}>
                <Plus className="mr-2 h-4 w-4" />
                Add Network
              </Button>
            ) : null}
          </div>
        </div>

        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          <Card>
            <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
              <CardTitle className="text-sm font-medium">Networks</CardTitle>
              <Network className="h-4 w-4 text-muted-foreground" />
            </CardHeader>
            <CardContent>
              <div className="text-2xl font-bold">{stats.totalNetworks}</div>
            </CardContent>
          </Card>
          <Card>
            <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
              <CardTitle className="text-sm font-medium">Attached VMs</CardTitle>
              <Badge variant="secondary">{stats.attachedVMs}</Badge>
            </CardHeader>
            <CardContent>
              <div className="text-sm text-muted-foreground">VMs created on a catalog network. Topology and QoS analytics stay deferred.</div>
            </CardContent>
          </Card>
          <Card>
            <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
              <CardTitle className="text-sm font-medium">Interfaces</CardTitle>
              <Link2 className="h-4 w-4 text-muted-foreground" />
            </CardHeader>
            <CardContent>
              <div className="text-2xl font-bold">{stats.totalInterfaces}</div>
            </CardContent>
          </Card>
          <Card>
            <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
              <CardTitle className="text-sm font-medium">Utilized Networks</CardTitle>
              <Badge variant="outline">{stats.utilizedNetworks}</Badge>
            </CardHeader>
            <CardContent>
              <div className="text-sm text-muted-foreground">Networks with VMs attached or named by an interface record.</div>
            </CardContent>
          </Card>
        </div>

        <Card>
          <CardHeader>
            <CardTitle>Networks</CardTitle>
            <CardDescription>
              Host bridges managed by NovaCron. Only administrators can create or delete networks; a network with VMs
              attached cannot be deleted.
            </CardDescription>
          </CardHeader>
          <CardContent>
            {loading ? (
              <div className="flex items-center text-sm text-muted-foreground">
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                Loading canonical network inventory…
              </div>
            ) : error ? (
              <div className="text-sm text-destructive">{error}</div>
            ) : networks.length === 0 ? (
              <div className="text-sm text-muted-foreground">No canonical networks have been created yet.</div>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Name</TableHead>
                    <TableHead>Bridge</TableHead>
                    <TableHead>CIDR</TableHead>
                    <TableHead>Gateway</TableHead>
                    <TableHead>VLAN</TableHead>
                    <TableHead>MTU</TableHead>
                    <TableHead>VMs</TableHead>
                    {canManageNetworks ? <TableHead className="text-right">Actions</TableHead> : null}
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {networks.map((entry) => (
                    <TableRow key={entry.id}>
                      <TableCell className="font-medium">{entry.name}</TableCell>
                      <TableCell>
                        <Badge variant="outline">{entry.bridge}</Badge>
                      </TableCell>
                      <TableCell>{entry.cidr}</TableCell>
                      <TableCell>{entry.gateway || 'none (L2 only)'}</TableCell>
                      <TableCell>{entry.vlan_id ?? 'untagged'}</TableCell>
                      <TableCell>{entry.mtu}</TableCell>
                      <TableCell>{entry.vm_count}</TableCell>
                      {canManageNetworks ? (
                        <TableCell className="text-right">
                          <Button
                            size="sm"
                            variant="outline"
                            onClick={() => deleteNetwork(entry)}
                            disabled={entry.vm_count > 0}
                            title={entry.vm_count > 0 ? 'Delete the VMs on this network first' : undefined}
                          >
                            <Trash2 className="mr-2 h-4 w-4" />
                            Delete
                          </Button>
                        </TableCell>
                      ) : null}
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>VM Interfaces</CardTitle>
            <CardDescription>
              Records only: adding or deleting one does not change the guest. A VM joins a network when it is created.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {vms.length === 0 ? (
              <div className="text-sm text-muted-foreground">No VMs are available for interface records.</div>
            ) : (
              vms.map((vm) => {
                const vmInterfaces = interfacesByVm[vm.id] || [];
                return (
                  <div key={vm.id} className="rounded-lg border p-4">
                    <div className="mb-3 flex items-center justify-between">
                      <div>
                        <div className="font-medium">{vm.name}</div>
                        <div className="text-xs text-muted-foreground">{vm.id}</div>
                      </div>
                      <Badge variant="outline">{vmInterfaces.length} interface(s)</Badge>
                    </div>
                    {vmInterfaces.length === 0 ? (
                      <div className="text-sm text-muted-foreground">No interfaces recorded.</div>
                    ) : (
                      <div className="space-y-2">
                        {vmInterfaces.map((entry) => (
                          <div key={entry.id} className="flex flex-col gap-2 rounded-md border p-3 md:flex-row md:items-center md:justify-between">
                            <div className="text-sm">
                              <div className="font-medium">{entry.name}</div>
                              <div className="text-muted-foreground">
                                MAC {entry.mac_address} · IP {entry.ip_address || 'unassigned'} · Network {recordedNetwork(entry)}
                              </div>
                            </div>
                            <Button size="sm" variant="outline" onClick={() => deleteInterface(vm.id, entry)}>
                              <Trash2 className="mr-2 h-4 w-4" />
                              Remove record
                            </Button>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </CardContent>
        </Card>

        <Dialog open={networkDialogOpen} onOpenChange={setNetworkDialogOpen}>
          <DialogContent>
            <DialogHeader>
              <DialogTitle>Create Network</DialogTitle>
              <DialogDescription>
                Creates a host bridge on this node. With a gateway the host joins the network at that address; leave it
                empty for a pure layer-2 network.
              </DialogDescription>
            </DialogHeader>
            <div className="space-y-4">
              <div className="space-y-2">
                <Label htmlFor="network-name">Name</Label>
                <Input
                  id="network-name"
                  value={networkForm.name}
                  onChange={(event) => setNetworkForm((current) => ({ ...current, name: event.target.value }))}
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="network-cidr">CIDR</Label>
                <Input
                  id="network-cidr"
                  value={networkForm.cidr}
                  onChange={(event) => setNetworkForm((current) => ({ ...current, cidr: event.target.value }))}
                  placeholder="192.0.2.0/24"
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="network-gateway">Gateway (optional)</Label>
                <Input
                  id="network-gateway"
                  value={networkForm.gateway}
                  onChange={(event) => setNetworkForm((current) => ({ ...current, gateway: event.target.value }))}
                  placeholder="192.0.2.1"
                />
              </div>
              <div className="grid grid-cols-2 gap-4">
                <div className="space-y-2">
                  <Label htmlFor="network-vlan">VLAN ID (optional)</Label>
                  <Input
                    id="network-vlan"
                    inputMode="numeric"
                    value={networkForm.vlanId}
                    onChange={(event) => setNetworkForm((current) => ({ ...current, vlanId: event.target.value }))}
                    placeholder="1-4094"
                  />
                </div>
                <div className="space-y-2">
                  <Label htmlFor="network-mtu">MTU (optional)</Label>
                  <Input
                    id="network-mtu"
                    inputMode="numeric"
                    value={networkForm.mtu}
                    onChange={(event) => setNetworkForm((current) => ({ ...current, mtu: event.target.value }))}
                    placeholder="1500"
                  />
                </div>
              </div>
            </div>
            <DialogFooter>
              <Button variant="outline" onClick={() => setNetworkDialogOpen(false)}>Cancel</Button>
              <Button onClick={createNetwork} disabled={saving || !networkForm.name.trim() || !networkForm.cidr.trim()}>
                {saving ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : null}
                Create Network
              </Button>
            </DialogFooter>
          </DialogContent>
        </Dialog>

        <Dialog open={interfaceDialogOpen} onOpenChange={setInterfaceDialogOpen}>
          <DialogContent>
            <DialogHeader>
              <DialogTitle>Record VM Interface</DialogTitle>
              <DialogDescription>
                Records an interface for this VM. Nothing is attached to the guest; to put a VM on a network, choose the
                network when you create it.
              </DialogDescription>
            </DialogHeader>
            <div className="space-y-4">
              <div className="space-y-2">
                <Label htmlFor="interface-vm">VM</Label>
                <Select value={interfaceForm.vmId} onValueChange={(value) => setInterfaceForm((current) => ({ ...current, vmId: value }))}>
                  <SelectTrigger id="interface-vm">
                    <SelectValue placeholder="Select VM" />
                  </SelectTrigger>
                  <SelectContent>
                    {vms.map((vm) => (
                      <SelectItem key={vm.id} value={vm.id}>
                        {vm.name}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div className="space-y-2">
                <Label htmlFor="interface-network">Network</Label>
                <Select
                  value={interfaceForm.networkId}
                  onValueChange={(value) => setInterfaceForm((current) => ({ ...current, networkId: value }))}
                >
                  <SelectTrigger id="interface-network">
                    <SelectValue placeholder="Select network" />
                  </SelectTrigger>
                  <SelectContent>
                    {networks.map((entry) => (
                      <SelectItem key={entry.id} value={entry.id}>
                        {entry.name}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div className="space-y-2">
                <Label htmlFor="interface-name">Interface Name</Label>
                <Input
                  id="interface-name"
                  value={interfaceForm.name}
                  onChange={(event) => setInterfaceForm((current) => ({ ...current, name: event.target.value }))}
                  placeholder="eth1"
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="interface-mac">MAC Address</Label>
                <Input
                  id="interface-mac"
                  value={interfaceForm.macAddress}
                  onChange={(event) => setInterfaceForm((current) => ({ ...current, macAddress: event.target.value }))}
                  placeholder="00:16:3e:12:34:56"
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="interface-ip">IP Address</Label>
                <Input
                  id="interface-ip"
                  value={interfaceForm.ipAddress}
                  onChange={(event) => setInterfaceForm((current) => ({ ...current, ipAddress: event.target.value }))}
                  placeholder="192.0.2.15"
                />
              </div>
            </div>
            <DialogFooter>
              <Button variant="outline" onClick={() => setInterfaceDialogOpen(false)}>Cancel</Button>
              <Button
                onClick={attachInterface}
                disabled={saving || !interfaceForm.vmId || !interfaceForm.name || !interfaceForm.macAddress}
              >
                {saving ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : null}
                Record Interface
              </Button>
            </DialogFooter>
          </DialogContent>
        </Dialog>
      </div>
    </AuthGuard>
  );
}
