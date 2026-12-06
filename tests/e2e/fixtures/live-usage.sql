-- Metered usage for live-stack.spec.ts: two completed migrations by the seeded
-- admin's organization (database/seeds/01_organizations.sql) in the previous
-- UTC calendar month, so "Generate last month" on /billing has something to
-- invoice. Needs NOVACRON_RATE_PER_MIGRATION > 0 on the api-server.
-- Idempotent: rerunning it against the same database adds nothing.
INSERT INTO usage_events (organization_id, event_type, quantity, unit, metadata, occurred_at)
SELECT 'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', 'migration', 1, 'migration',
       jsonb_build_object('source', 'tests/e2e/fixtures/live-usage.sql', 'n', n),
       date_trunc('month', NOW() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC' - INTERVAL '10 days' + n * INTERVAL '1 hour'
FROM generate_series(1, 2) AS n
WHERE NOT EXISTS (
  SELECT 1 FROM usage_events WHERE metadata->>'source' = 'tests/e2e/fixtures/live-usage.sql'
);
