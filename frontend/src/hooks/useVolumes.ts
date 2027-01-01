'use client';

import { useCallback, useEffect, useState } from 'react';

import { useToast } from '@/components/ui/use-toast';
import {
  changeVolumeTier as changeVolumeTierRequest,
  createVolume as createVolumeRequest,
  deleteVolume as deleteVolumeRequest,
  listVolumes,
  type VolumeRecord,
  type VolumeTier,
} from '@/lib/graphql/volumes';
import { isAdminRole, useRole } from '@/lib/roles';

// The server limits the GraphQL volume API to admin/super-admin (403 for
// everyone else); other roles skip the request and get this explanation. The
// role is known only after mount, so nothing is requested before then.
export const VOLUMES_ADMIN_ONLY = 'The volume API is limited to administrators.';

export function useVolumes() {
  const { toast } = useToast();
  const [volumes, setVolumes] = useState<VolumeRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [creating, setCreating] = useState(false);
  const [changingTier, setChangingTier] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const isAdmin = useRole(isAdminRole);
  const restricted = isAdmin === false;

  const refresh = useCallback(async () => {
    if (isAdmin === undefined) {
      return;
    }
    if (restricted) {
      setVolumes([]);
      setError(VOLUMES_ADMIN_ONLY);
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);

    try {
      const nextVolumes = await listVolumes();
      setVolumes(nextVolumes);
    } catch (requestError) {
      setError(
        requestError instanceof Error ? requestError.message : 'Failed to load volumes from the canonical GraphQL API.',
      );
      setVolumes([]);
    } finally {
      setLoading(false);
    }
  }, [isAdmin, restricted]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const createVolume = useCallback(
    async (input: { name: string; size: number; tier: VolumeTier }) => {
      setCreating(true);
      setError(null);

      try {
        await createVolumeRequest(input);
        toast({
          title: 'Volume created',
          description: `${input.name} was created on the canonical GraphQL surface.`,
        });
        await refresh();
      } catch (requestError) {
        const message =
          requestError instanceof Error ? requestError.message : 'Failed to create volume.';
        setError(message);
        toast({
          title: 'Create volume failed',
          description: message,
          variant: 'destructive',
        });
      } finally {
        setCreating(false);
      }
    },
    [refresh, toast],
  );

  const changeVolumeTier = useCallback(
    async (id: string, tier: VolumeTier) => {
      setChangingTier(id);
      setError(null);

      try {
        await changeVolumeTierRequest(id, tier);
        toast({
          title: 'Tier label updated',
          description: `Volume ${id} is now labelled ${tier}; its data was not moved.`,
        });
        await refresh();
      } catch (requestError) {
        const message =
          requestError instanceof Error ? requestError.message : 'Failed to change volume tier.';
        setError(message);
        toast({
          title: 'Tier update failed',
          description: message,
          variant: 'destructive',
        });
      } finally {
        setChangingTier(null);
      }
    },
    [refresh, toast],
  );

  // Throws on failure, so the confirmation dialog can show why.
  const deleteVolume = useCallback(
    async (volume: VolumeRecord) => {
      await deleteVolumeRequest(volume.id);
      toast({ title: 'Volume deleted', description: `${volume.name} and its data were removed.` });
      await refresh();
    },
    [refresh, toast],
  );

  return {
    volumes,
    restricted,
    loading,
    creating,
    changingTier,
    error,
    refresh,
    createVolume,
    changeVolumeTier,
    deleteVolume,
  };
}
