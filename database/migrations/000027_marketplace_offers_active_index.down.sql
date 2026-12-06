-- Migration: marketplace_offers_active_index
-- Created: 2026-12-05
-- Direction: DOWN
-- Description: Drops the active-offer browse index.

DROP INDEX IF EXISTS idx_marketplace_offers_active_created;
