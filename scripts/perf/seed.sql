-- NovaCron perf seed: realistic row volume for load and query drills.
--
-- Run after the migrations and database/seeds/01_organizations.sql +
-- 02_users.sql, through scripts/perf/seed.sh (which passes the psql
-- variables below). Re-runnable: every perf row is keyed off organizations
-- whose slug starts with 'perf-org-', and those rows are removed first.
--
-- Volume (defaults): 20 organizations, 300 users (password Password123!,
-- users 1..200 role operator, 201..280 viewer, 281..300 admin), :vms VM rows (rows only: no
-- qemu; node ids perf-node-01..08, never this server's own node id so the
-- boot-time reconciler leaves them alone), :events usage_events over the last
-- 90 days, 10 marketplace operators with 20 nodes, :offers offers, :orders
-- orders with reviews on a third of the ended ones, and 12 monthly invoices
-- per organization with 4 lines each.

\set ON_ERROR_STOP on
\if :{?vms}
\else
  \set vms 4000
\endif
\if :{?events}
\else
  \set events 50000
\endif
\if :{?offers}
\else
  \set offers 300
\endif
\if :{?orders}
\else
  \set orders 400
\endif

BEGIN;

-- ---------------------------------------------------------------- reset
CREATE TEMP TABLE perf_orgs ON COMMIT DROP AS
  SELECT id FROM organizations WHERE slug LIKE 'perf-org-%';
DELETE FROM marketplace_reviews WHERE reviewer_organization_id IN (SELECT id FROM perf_orgs);
DELETE FROM marketplace_orders WHERE buyer_organization_id IN (SELECT id FROM perf_orgs)
   OR offer_id IN (SELECT id FROM marketplace_offers WHERE operator_organization_id IN (SELECT id FROM perf_orgs));
DELETE FROM marketplace_payouts WHERE operator_organization_id IN (SELECT id FROM perf_orgs);
DELETE FROM marketplace_offers WHERE operator_organization_id IN (SELECT id FROM perf_orgs);
DELETE FROM marketplace_nodes WHERE operator_organization_id IN (SELECT id FROM perf_orgs);
DELETE FROM marketplace_operators WHERE organization_id IN (SELECT id FROM perf_orgs);
DELETE FROM invoices WHERE organization_id IN (SELECT id FROM perf_orgs);
DELETE FROM usage_events WHERE organization_id IN (SELECT id FROM perf_orgs);
DELETE FROM vms WHERE organization_id IN (SELECT id FROM perf_orgs);
DELETE FROM users WHERE organization_id IN (SELECT id FROM perf_orgs) OR email LIKE 'perf-user-%@perf.novacron.test';
DELETE FROM organizations WHERE id IN (SELECT id FROM perf_orgs);

-- ---------------------------------------------------------- organizations
INSERT INTO organizations (id, name, slug, size)
SELECT md5('perf-org-' || g)::uuid, 'Perf Org ' || g, 'perf-org-' || lpad(g::text, 2, '0'), '10-50'
FROM generate_series(1, 20) g;

-- ------------------------------------------------------------------ users
-- One bcrypt hash (cost 10, as the seeds) shared by every perf user: hashing
-- 300 times would only slow the seed down.
WITH h AS (SELECT crypt('Password123!', gen_salt('bf', 10)) AS hash)
INSERT INTO users (id, email, username, password_hash, first_name, last_name,
                   organization_id, role, status, email_verified)
SELECT md5('perf-user-' || g)::uuid,
       'perf-user-' || lpad(g::text, 3, '0') || '@perf.novacron.test',
       'perf_user_' || lpad(g::text, 3, '0'),
       h.hash, 'Perf', 'User ' || g,
       md5('perf-org-' || (1 + (g - 1) % 20))::uuid,
       (CASE WHEN g <= 200 THEN 'operator' WHEN g <= 280 THEN 'viewer' ELSE 'admin' END)::user_role,
       'active', true
FROM generate_series(1, 300) g, h;

-- -------------------------------------------------------------------- vms
INSERT INTO vms (id, name, node_id, state, cpu_cores, memory_mb, disk_gb, os_type,
                 owner_id, organization_id, created_at, updated_at)
SELECT md5('perf-vm-' || g)::uuid,
       'perf-vm-' || g,
       'perf-node-' || lpad((1 + g % 8)::text, 2, '0'),
       (ARRAY['running','stopped','stopped','paused','error'])[1 + g % 5]::vm_state,
       1 + g % 8, 512 * (1 + g % 16), 10 * (1 + g % 10), 'linux',
       md5('perf-user-' || (1 + (g - 1) % 300))::uuid,
       md5('perf-org-' || (1 + ((g - 1) % 300) % 20))::uuid,
       NOW() - (g % 2160) * INTERVAL '1 hour',
       NOW() - (g % 240) * INTERVAL '1 hour'
FROM generate_series(1, :vms) g;

-- ----------------------------------------------------------- usage_events
INSERT INTO usage_events (organization_id, user_id, event_type, vm_id, source_node_id,
                          target_node_id, quantity, unit, occurred_at)
SELECT md5('perf-org-' || (1 + g % 20))::uuid,
       NULL,
       et.t,
       md5('perf-vm-' || (1 + (g::bigint * 7919) % :vms))::uuid,
       'perf-node-' || lpad((1 + g % 8)::text, 2, '0'),
       CASE WHEN et.t = 'migration' THEN 'perf-node-' || lpad((1 + (g + 3) % 8)::text, 2, '0') END,
       CASE et.t WHEN 'vcpu_seconds' THEN 60 * (1 + g % 8)
                 WHEN 'egress_bytes' THEN 1048576 * (1 + g % 512)
                 WHEN 'job_seconds' THEN 1 + g % 600
                 ELSE 1 END,
       CASE et.t WHEN 'vcpu_seconds' THEN 'vcpu_seconds' WHEN 'egress_bytes' THEN 'bytes'
                 WHEN 'job_seconds' THEN 'seconds' ELSE 'count' END,
       NOW() - ((g::bigint * 104729) % (90 * 86400)) * INTERVAL '1 second'
FROM generate_series(1, :events) g
CROSS JOIN LATERAL (SELECT (ARRAY['vcpu_seconds','vcpu_seconds','vcpu_seconds','egress_bytes','job_seconds','migration'])[1 + g % 6] AS t) et;

-- ------------------------------------------------------------ marketplace
INSERT INTO marketplace_operators (organization_id, display_name, description, contact_email)
SELECT md5('perf-org-' || g)::uuid, 'Perf Operator ' || g, 'Perf seed operator ' || g,
       'ops' || g || '@perf.novacron.test'
FROM generate_series(1, 10) g;

INSERT INTO marketplace_nodes (node_id, operator_organization_id)
SELECT 'perf-mp-node-' || lpad(g::text, 2, '0'), md5('perf-org-' || (1 + (g - 1) % 10))::uuid
FROM generate_series(1, 20) g;

INSERT INTO marketplace_offers (id, operator_organization_id, node_id, title, description, tags,
       usd_per_vcpu_hour, usd_per_gb_egress, usd_per_migration,
       max_vcpus, max_memory_mb, max_disk_gb, status, created_at, updated_at)
SELECT md5('perf-offer-' || g)::uuid,
       md5('perf-org-' || (1 + (g - 1) % 10))::uuid,
       'perf-mp-node-' || lpad((1 + (g - 1) % 20)::text, 2, '0'),
       'Perf offer ' || g, 'Seeded offer number ' || g || ' for load drills.',
       ARRAY['perf', (ARRAY['gpu','ssd','arm','eu','us'])[1 + g % 5]],
       0.01 + (g % 50) * 0.001, 0.05, 0.10,
       2 + g % 30, 1024 * (2 + g % 62), 20 + g % 480,
       (ARRAY['active','active','active','active','active','active','draft','paused'])[1 + g % 8],
       NOW() - (g % 720) * INTERVAL '1 hour', NOW()
FROM generate_series(1, :offers) g;

INSERT INTO marketplace_orders (id, offer_id, buyer_organization_id, buyer_user_id, vm_id, name,
       vcpus, memory_mb, disk_gb, image, usd_per_vcpu_hour, usd_per_gb_egress, usd_per_migration,
       take_rate, status, created_at, started_at, ended_at)
SELECT md5('perf-order-' || g)::uuid,
       md5('perf-offer-' || (1 + (g * 31) % :offers))::uuid,
       md5('perf-org-' || (1 + g % 20))::uuid,
       md5('perf-user-' || (1 + g % 200))::uuid,
       md5('perf-order-vm-' || g)::uuid,
       'perf-order-' || g, 1 + g % 2, 512, 10, 'cirros',
       0.02, 0.05, 0.10, 0.12,
       s.st,
       NOW() - (g % 1440) * INTERVAL '1 hour',
       CASE WHEN s.st IN ('active','completed','cancelled') THEN NOW() - (g % 1440) * INTERVAL '1 hour' + INTERVAL '2 minutes' END,
       CASE WHEN s.st IN ('completed','cancelled') THEN NOW() - (g % 100) * INTERVAL '1 hour' END
FROM generate_series(1, :orders) g
CROSS JOIN LATERAL (SELECT (ARRAY['completed','completed','cancelled','failed','completed','completed'])[1 + g % 6] AS st) s;

INSERT INTO marketplace_reviews (order_id, offer_id, reviewer_organization_id, rating, comment)
SELECT o.id, o.offer_id, o.buyer_organization_id, 1 + (row_number() OVER (ORDER BY o.id))::int % 5, 'perf review'
FROM marketplace_orders o
WHERE o.buyer_organization_id IN (SELECT id FROM organizations WHERE slug LIKE 'perf-org-%')
  AND o.status IN ('completed','cancelled')
  AND ('x' || substr(o.id::text, 1, 8))::bit(32)::int % 3 = 0;

-- --------------------------------------------------------------- invoices
INSERT INTO invoices (id, number, organization_id, period_start, period_end, total_cents,
                      status, rate_card, issued_at, paid_at)
SELECT md5('perf-inv-' || o || '-' || m)::uuid,
       'INV-PERF-' || lpad(o::text, 2, '0') || '-' || lpad(m::text, 2, '0'),
       md5('perf-org-' || o)::uuid,
       date_trunc('month', NOW()) - m * INTERVAL '1 month',
       date_trunc('month', NOW()) - (m - 1) * INTERVAL '1 month',
       1000 + o * 137 + m * 11,
       CASE WHEN m > 2 THEN 'paid' ELSE 'open' END,
       '{"per_vcpu_hour":0.03,"per_gb_egress":0.09,"per_job_second":0.0001,"per_migration":0.05}'::jsonb,
       date_trunc('month', NOW()) - (m - 1) * INTERVAL '1 month' + INTERVAL '1 hour',
       CASE WHEN m > 2 THEN date_trunc('month', NOW()) - (m - 1) * INTERVAL '1 month' + INTERVAL '3 days' END
FROM generate_series(1, 20) o, generate_series(1, 12) m;

INSERT INTO invoice_lines (invoice_id, kind, description, quantity, unit, unit_price_usd, amount_cents)
SELECT i.id, k.kind, k.descr, 100, k.unit, 0.03, 300
FROM invoices i
JOIN organizations org ON org.id = i.organization_id AND org.slug LIKE 'perf-org-%'
CROSS JOIN (VALUES ('egress','Network egress','GB'), ('vcpu','Compute','vCPU hour'),
                   ('job','Fabric jobs','job second'), ('migration','Migrations','migration')) k(kind, descr, unit);

COMMIT;

ANALYZE;

SELECT 'organizations' AS tbl, count(*) FROM organizations
UNION ALL SELECT 'users', count(*) FROM users
UNION ALL SELECT 'vms', count(*) FROM vms
UNION ALL SELECT 'usage_events', count(*) FROM usage_events
UNION ALL SELECT 'marketplace_offers', count(*) FROM marketplace_offers
UNION ALL SELECT 'marketplace_orders', count(*) FROM marketplace_orders
UNION ALL SELECT 'marketplace_reviews', count(*) FROM marketplace_reviews
UNION ALL SELECT 'invoices', count(*) FROM invoices
UNION ALL SELECT 'invoice_lines', count(*) FROM invoice_lines;
