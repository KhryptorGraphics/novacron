-- Migration: vms_org_created_index
-- Created: 2026-12-05
-- Direction: DOWN
-- Description: Drops the tenant VM list index.

DROP INDEX IF EXISTS idx_vms_org_created;
