-- Migration: vm_backups
-- Created: 2026-12-04
-- Direction: UP
-- Description: Full-copy VM disk backups. Each row records one qcow2 copy of a
-- KVM guest's disk taken on node_id with the guest paused, plus the VM config
-- needed to restore it. Restores are local to the node that holds the file.

CREATE TABLE vm_backups (
  id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  vm_id UUID NOT NULL,
  vm_name TEXT NOT NULL,
  organization_id UUID REFERENCES organizations(id) ON DELETE SET NULL,
  node_id TEXT NOT NULL,
  path TEXT NOT NULL,
  size_bytes BIGINT NOT NULL DEFAULT 0,
  sha256 TEXT NOT NULL DEFAULT '',
  vm_config JSONB NOT NULL,
  status TEXT NOT NULL DEFAULT 'running' CHECK (status IN ('running','completed','failed')),
  error TEXT NOT NULL DEFAULT '',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  completed_at TIMESTAMPTZ
);

CREATE INDEX idx_vm_backups_vm ON vm_backups(vm_id, created_at DESC);

-- At most one running backup per VM: two concurrent requests cannot both
-- pause the guest and copy its disk.
CREATE UNIQUE INDEX idx_vm_backups_one_running ON vm_backups(vm_id) WHERE status = 'running';

-- A restore creates the VM with the backup file as its image, and the create
-- path records the image reference in vms.os_type. Backup paths (and many
-- image paths) exceed the original 50 characters.
ALTER TABLE vms ALTER COLUMN os_type TYPE TEXT;
