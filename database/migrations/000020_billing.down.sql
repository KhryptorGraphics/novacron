-- Migration: billing
-- Created: 2026-12-04
-- Direction: DOWN
-- Description: Reverts the collection and invoicing plane. invoice_lines
-- references invoices, so it drops first; the usage_events origin columns are
-- dropped after their index.

DROP INDEX IF EXISTS idx_invoice_lines_invoice;
DROP TABLE IF EXISTS invoice_lines;
DROP TABLE IF EXISTS invoices;

DROP INDEX IF EXISTS idx_usage_events_origin;
ALTER TABLE usage_events DROP COLUMN IF EXISTS origin_event_id;
ALTER TABLE usage_events DROP COLUMN IF EXISTS origin_node_id;
