-- Migration: networks_tenancy
-- Created: 2026-12-05
-- Direction: UP
-- Description: Gives each network an owning organization (finding M6: any
-- tenant could attach VMs to any network). Only the owner's VMs may attach
-- unless an admin marks the network shared. Rows that exist before this
-- migration are assigned to the default organization (000010); the default
-- is dropped afterwards so every new network names its owner. ADD COLUMN with
-- a constant default backfills without rewriting rows or firing the
-- updated_at trigger.

ALTER TABLE networks
    ADD COLUMN organization_id UUID NOT NULL DEFAULT '00000000-0000-0000-0000-000000000001'
        REFERENCES organizations(id) ON DELETE RESTRICT,
    ADD COLUMN shared BOOLEAN NOT NULL DEFAULT false;
ALTER TABLE networks ALTER COLUMN organization_id DROP DEFAULT;

CREATE INDEX idx_networks_organization_id ON networks(organization_id);

COMMENT ON COLUMN networks.organization_id IS 'Owning organization; only its VMs may attach unless shared. Pre-existing rows were assigned to the default organization.';
COMMENT ON COLUMN networks.shared IS 'Admin-set: any organization''s VMs may attach to this network.';
