-- Clean seed data
-- Removes exactly the rows the seed files 01-05 insert, and nothing else,
-- in one transaction: either every seeded row goes or none does.
--
-- Rows that only describe a seeded row go with it through ON DELETE CASCADE
-- (metrics, snapshots, interfaces, sessions, API keys, quotas, tokens). Two
-- references to seeded users have no ON DELETE action and would block the
-- delete; they are cleared rather than deleting the referencing rows.
-- Billing records (usage_events, invoices, marketplace_orders) restrict the
-- deletion of their organization: if one references a seeded organization the
-- transaction fails and nothing is removed, because billing history is not
-- seed data.

BEGIN;

CREATE TEMP TABLE seed_orgs (id uuid PRIMARY KEY) ON COMMIT DROP;
INSERT INTO seed_orgs VALUES
    ('a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11'), ('b0eebc99-9c0b-4ef8-bb6d-6bb9bd380a12'),
    ('c0eebc99-9c0b-4ef8-bb6d-6bb9bd380a13'), ('d0eebc99-9c0b-4ef8-bb6d-6bb9bd380a14'),
    ('e0eebc99-9c0b-4ef8-bb6d-6bb9bd380a15');

CREATE TEMP TABLE seed_users (id uuid PRIMARY KEY) ON COMMIT DROP;
INSERT INTO seed_users VALUES
    ('a1eebc99-9c0b-4ef8-bb6d-6bb9bd380a11'), ('a2eebc99-9c0b-4ef8-bb6d-6bb9bd380a12'),
    ('b1eebc99-9c0b-4ef8-bb6d-6bb9bd380a13'), ('b2eebc99-9c0b-4ef8-bb6d-6bb9bd380a14'),
    ('c1eebc99-9c0b-4ef8-bb6d-6bb9bd380a15'), ('c2eebc99-9c0b-4ef8-bb6d-6bb9bd380a16'),
    ('d1eebc99-9c0b-4ef8-bb6d-6bb9bd380a17'), ('d2eebc99-9c0b-4ef8-bb6d-6bb9bd380a18'),
    ('d3eebc99-9c0b-4ef8-bb6d-6bb9bd380a19');

CREATE TEMP TABLE seed_nodes (id uuid PRIMARY KEY) ON COMMIT DROP;
INSERT INTO seed_nodes VALUES
    ('f1eebc99-9c0b-4ef8-bb6d-6bb9bd380b01'), ('f2eebc99-9c0b-4ef8-bb6d-6bb9bd380b02'),
    ('f3eebc99-9c0b-4ef8-bb6d-6bb9bd380b03'), ('f4eebc99-9c0b-4ef8-bb6d-6bb9bd380b04'),
    ('f5eebc99-9c0b-4ef8-bb6d-6bb9bd380b05'), ('f6eebc99-9c0b-4ef8-bb6d-6bb9bd380b06'),
    ('f7eebc99-9c0b-4ef8-bb6d-6bb9bd380b07'), ('f8eebc99-9c0b-4ef8-bb6d-6bb9bd380b08'),
    ('f9eebc99-9c0b-4ef8-bb6d-6bb9bd380b09');

CREATE TEMP TABLE seed_vms (id uuid PRIMARY KEY) ON COMMIT DROP;
INSERT INTO seed_vms VALUES
    ('91eebc99-9c0b-4ef8-bb6d-6bb9bd380c01'), ('92eebc99-9c0b-4ef8-bb6d-6bb9bd380c02'),
    ('93eebc99-9c0b-4ef8-bb6d-6bb9bd380c03'), ('94eebc99-9c0b-4ef8-bb6d-6bb9bd380c04'),
    ('95eebc99-9c0b-4ef8-bb6d-6bb9bd380c05'), ('96eebc99-9c0b-4ef8-bb6d-6bb9bd380c06'),
    ('97eebc99-9c0b-4ef8-bb6d-6bb9bd380c07'), ('98eebc99-9c0b-4ef8-bb6d-6bb9bd380c08'),
    ('99eebc99-9c0b-4ef8-bb6d-6bb9bd380c09'), ('9aeebc99-9c0b-4ef8-bb6d-6bb9bd380c10');

-- Seeded metrics (05_metrics.sql) also go with their VMs and nodes by cascade;
-- deleting them first keeps that explicit.
DELETE FROM vm_metrics WHERE vm_id IN (SELECT id FROM seed_vms);
DELETE FROM node_metrics WHERE node_id IN (SELECT id::text FROM seed_nodes);

-- 04_vms.sql
DELETE FROM network_interfaces WHERE id IN (
    '71eebc99-9c0b-4ef8-bb6d-6bb9bd380f01', '72eebc99-9c0b-4ef8-bb6d-6bb9bd380f02',
    '73eebc99-9c0b-4ef8-bb6d-6bb9bd380f03');
DELETE FROM storage_volumes WHERE id IN (
    '61eebc99-9c0b-4ef8-bb6d-6bb9bd380e01', '62eebc99-9c0b-4ef8-bb6d-6bb9bd380e02',
    '63eebc99-9c0b-4ef8-bb6d-6bb9bd380e03');
DELETE FROM snapshots WHERE id IN (
    '51eebc99-9c0b-4ef8-bb6d-6bb9bd380d01', '52eebc99-9c0b-4ef8-bb6d-6bb9bd380d02',
    '53eebc99-9c0b-4ef8-bb6d-6bb9bd380d03');
DELETE FROM vms WHERE id IN (SELECT id FROM seed_vms);

-- 03_nodes.sql
DELETE FROM nodes WHERE id IN (SELECT id FROM seed_nodes);

-- 02_users.sql
UPDATE alerts SET acknowledged_by = NULL WHERE acknowledged_by IN (SELECT id FROM seed_users);
UPDATE jobs SET created_by = NULL WHERE created_by IN (SELECT id FROM seed_users);
DELETE FROM api_keys WHERE id IN (
    'e1eebc99-9c0b-4ef8-bb6d-6bb9bd380a20', 'e2eebc99-9c0b-4ef8-bb6d-6bb9bd380a21',
    'e3eebc99-9c0b-4ef8-bb6d-6bb9bd380a22');
DELETE FROM users WHERE id IN (SELECT id FROM seed_users);

-- 01_organizations.sql
DELETE FROM organizations WHERE id IN (SELECT id FROM seed_orgs);

COMMIT;
