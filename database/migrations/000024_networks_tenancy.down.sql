-- Migration: networks_tenancy
-- Created: 2026-12-05
-- Direction: DOWN
-- Description: Drops the networks ownership columns and their index (the
-- column comments and foreign key go with the columns).

DROP INDEX IF EXISTS idx_networks_organization_id;
ALTER TABLE networks DROP COLUMN IF EXISTS shared, DROP COLUMN IF EXISTS organization_id;
