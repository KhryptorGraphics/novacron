-- Migration: marketplace
-- Created: 2026-12-04
-- Direction: UP
-- Description: The capacity marketplace catalog, held on the control-plane
-- node an operator and buyer talk to. An operator (an organization) is
-- assigned fabric nodes by an admin, lists offers on them at its own prices,
-- and buyers order KVM guests on those nodes. Each order snapshots the offer's
-- prices and the platform take rate, so later price edits never reprice a
-- running guest. Reviews are one per order; payouts collect the operator's net
-- of paid marketplace invoice lines (invoice_lines.payout_id, 000020).

CREATE TABLE marketplace_operators (
    organization_id UUID PRIMARY KEY REFERENCES organizations(id) ON DELETE CASCADE,
    display_name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    contact_email TEXT NOT NULL DEFAULT '',
    stripe_account_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','suspended')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE marketplace_nodes (
    node_id TEXT PRIMARY KEY,
    operator_organization_id UUID NOT NULL REFERENCES marketplace_operators(organization_id) ON DELETE CASCADE,
    assigned_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE marketplace_offers (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    operator_organization_id UUID NOT NULL REFERENCES marketplace_operators(organization_id) ON DELETE CASCADE,
    node_id TEXT NOT NULL REFERENCES marketplace_nodes(node_id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    tags TEXT[] NOT NULL DEFAULT '{}',
    usd_per_vcpu_hour NUMERIC(18,8) NOT NULL CHECK (usd_per_vcpu_hour >= 0),
    usd_per_gb_egress NUMERIC(18,8) NOT NULL DEFAULT 0 CHECK (usd_per_gb_egress >= 0),
    usd_per_migration NUMERIC(18,8) NOT NULL DEFAULT 0 CHECK (usd_per_migration >= 0),
    max_vcpus INT NOT NULL CHECK (max_vcpus > 0),
    max_memory_mb INT NOT NULL CHECK (max_memory_mb > 0),
    max_disk_gb INT NOT NULL CHECK (max_disk_gb > 0),
    status TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft','active','paused','retired')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE marketplace_orders (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    offer_id UUID NOT NULL REFERENCES marketplace_offers(id) ON DELETE RESTRICT,
    buyer_organization_id UUID NOT NULL REFERENCES organizations(id) ON DELETE RESTRICT,
    buyer_user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    vm_id UUID,
    name TEXT NOT NULL,
    vcpus INT NOT NULL, memory_mb INT NOT NULL, disk_gb INT NOT NULL,
    image TEXT NOT NULL DEFAULT '',
    usd_per_vcpu_hour NUMERIC(18,8) NOT NULL, usd_per_gb_egress NUMERIC(18,8) NOT NULL, usd_per_migration NUMERIC(18,8) NOT NULL,
    take_rate NUMERIC(6,5) NOT NULL,
    status TEXT NOT NULL DEFAULT 'provisioning' CHECK (status IN ('provisioning','active','completed','cancelled','failed')),
    error TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), started_at TIMESTAMPTZ, ended_at TIMESTAMPTZ
);

CREATE INDEX idx_marketplace_orders_buyer ON marketplace_orders(buyer_organization_id, created_at DESC);
CREATE INDEX idx_marketplace_orders_vm ON marketplace_orders(vm_id);

CREATE TABLE marketplace_reviews (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    order_id UUID UNIQUE NOT NULL REFERENCES marketplace_orders(id) ON DELETE CASCADE,
    offer_id UUID NOT NULL REFERENCES marketplace_offers(id) ON DELETE CASCADE,
    reviewer_organization_id UUID NOT NULL,
    rating INT NOT NULL CHECK (rating BETWEEN 1 AND 5),
    comment TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE marketplace_payouts (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    operator_organization_id UUID NOT NULL REFERENCES marketplace_operators(organization_id) ON DELETE RESTRICT,
    gross_cents BIGINT NOT NULL, fee_cents BIGINT NOT NULL, net_cents BIGINT NOT NULL,
    status TEXT NOT NULL DEFAULT 'accrued' CHECK (status IN ('accrued','paid')),
    payment_provider TEXT NOT NULL DEFAULT '', payment_reference TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), paid_at TIMESTAMPTZ
);
