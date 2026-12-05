-- Migration: billing
-- Created: 2026-12-04
-- Direction: UP
-- Description: The collection and invoicing plane on top of the metering
-- plane (000010). usage_events gains origin provenance so a node can import a
-- peer's events without double-counting: origin_node_id/origin_event_id are
-- NULL for locally-produced rows and carry the peer's node id and event id for
-- imported ones, guarded by a partial unique index so a retried collection is
-- idempotent. invoices and invoice_lines turn measured usage into numbered,
-- priced documents with an optional payment trail (Stripe checkout or a manual
-- reference).

ALTER TABLE usage_events ADD COLUMN IF NOT EXISTS origin_node_id TEXT;
ALTER TABLE usage_events ADD COLUMN IF NOT EXISTS origin_event_id BIGINT;

CREATE UNIQUE INDEX IF NOT EXISTS idx_usage_events_origin
    ON usage_events(origin_node_id, origin_event_id)
    WHERE origin_node_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS invoices (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    number TEXT UNIQUE NOT NULL,
    organization_id UUID NOT NULL REFERENCES organizations(id) ON DELETE RESTRICT,
    period_start TIMESTAMPTZ NOT NULL,
    period_end TIMESTAMPTZ NOT NULL,
    currency TEXT NOT NULL DEFAULT 'usd',
    total_cents BIGINT NOT NULL CHECK (total_cents >= 0),
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','paid','void')),
    rate_card JSONB NOT NULL,
    payment_provider TEXT, payment_reference TEXT, payment_url TEXT,
    issued_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), paid_at TIMESTAMPTZ, voided_at TIMESTAMPTZ,
    UNIQUE (organization_id, period_start, period_end)
);

CREATE TABLE IF NOT EXISTS invoice_lines (
    id BIGSERIAL PRIMARY KEY,
    invoice_id UUID NOT NULL REFERENCES invoices(id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (kind IN ('egress','vcpu','job','migration','marketplace')),
    description TEXT NOT NULL,
    quantity NUMERIC(24,6) NOT NULL,
    unit TEXT NOT NULL,
    unit_price_usd NUMERIC(18,8) NOT NULL,
    amount_cents BIGINT NOT NULL CHECK (amount_cents >= 0),
    order_id UUID, offer_id UUID, operator_organization_id UUID,
    fee_cents BIGINT NOT NULL DEFAULT 0,
    payout_id UUID
);

CREATE INDEX IF NOT EXISTS idx_invoice_lines_invoice ON invoice_lines(invoice_id);
