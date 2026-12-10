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
import { useToast } from '@/components/ui/use-toast';
import { deleteVM } from '@/lib/api/vms';

export type DeleteVMDialogProps = {
  vmId: string;
  vmName: string;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onDeleted?: (vmId: string) => void;
};

// DELETE /vms/{id} removes the guest and its disk, then the row. A driver
// failure keeps the row and surfaces the server message here.
export function DeleteVMDialog({ vmId, vmName, open, onOpenChange, onDeleted }: DeleteVMDialogProps) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [error, setError] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    if (open) {
      setError(null);
    }
  }, [open]);

  const confirm = async () => {
    setError(null);
    setDeleting(true);
    try {
      await deleteVM(vmId);
      toast({ title: 'VM deleted', description: `${vmName} and its disk were removed.` });
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ['vms'] }),
        queryClient.invalidateQueries({ queryKey: ['vm', vmId] }),
      ]);
      onDeleted?.(vmId);
      onOpenChange(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setDeleting(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={(next) => !deleting && onOpenChange(next)}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Delete {vmName}?</DialogTitle>
          <DialogDescription>
            The guest is stopped and its disk removed, then its record is deleted. This cannot be undone.
          </DialogDescription>
        </DialogHeader>
        {error ? (
          <Alert variant="destructive">
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        ) : null}
        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)} disabled={deleting}>
            Cancel
          </Button>
          <Button variant="destructive" onClick={() => void confirm()} disabled={deleting}>
            {deleting ? <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" /> : null}
            Delete
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
