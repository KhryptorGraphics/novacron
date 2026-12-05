-- Migration: vm_backups
-- Created: 2026-12-04
-- Direction: DOWN
-- Description: Drops the VM backup catalog. Backup files on disk are left in
-- place; only their records go.

DROP INDEX IF EXISTS idx_vm_backups_one_running;
DROP INDEX IF EXISTS idx_vm_backups_vm;
DROP TABLE IF EXISTS vm_backups;

ALTER TABLE vms ALTER COLUMN os_type TYPE VARCHAR(50) USING left(os_type, 50);
