-- Migration: vms_org_created_index
-- Created: 2026-12-05
-- Direction: UP
-- Description: Index for the tenant VM lists (GET /api/vms and
-- /api/monitoring/vms for non-admin callers): WHERE organization_id = $1
-- ORDER BY created_at DESC, and the legacy WHERE organization_id IS NULL
-- variant. Without it both are a sequential scan plus sort of all VMs
-- (PerfDrills: 26 ms at 100k rows; 8.9 ms with the index, 0.15 ms for the
-- NULL variant).

CREATE INDEX IF NOT EXISTS idx_vms_org_created ON vms (organization_id, created_at DESC);
