-- Migration: marketplace
-- Created: 2026-12-04
-- Direction: DOWN
-- Description: Reverts the marketplace catalog, dropping tables in the reverse
-- of their creation order so no foreign key is left dangling.

DROP TABLE IF EXISTS marketplace_payouts;
DROP TABLE IF EXISTS marketplace_reviews;
DROP INDEX IF EXISTS idx_marketplace_orders_vm;
DROP INDEX IF EXISTS idx_marketplace_orders_buyer;
DROP TABLE IF EXISTS marketplace_orders;
DROP TABLE IF EXISTS marketplace_offers;
DROP TABLE IF EXISTS marketplace_nodes;
DROP TABLE IF EXISTS marketplace_operators;
