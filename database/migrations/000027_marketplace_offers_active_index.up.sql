-- Migration: marketplace_offers_active_index
-- Created: 2026-12-05
-- Direction: UP
-- Description: Partial index for the marketplace browse (GET
-- /api/marketplace/offers): WHERE f.status = 'active' ORDER BY f.created_at
-- DESC. Operators create drafts freely, so drafts far outnumber active offers
-- and the browse was a sequential scan filtering them out (PerfDrills: 11.3 ms
-- over 45,856 offers with 226 active; 0.67 ms with this index).

CREATE INDEX IF NOT EXISTS idx_marketplace_offers_active_created
    ON marketplace_offers (created_at DESC) WHERE status = 'active';
