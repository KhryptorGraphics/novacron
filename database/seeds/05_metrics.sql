-- Seed Metrics
-- Sample metric history for the seeded VMs and nodes only (never for VMs or
-- hosts the api-server records itself). Units follow the column comments of
-- migration 000023: cpu_usage and *_percent in percent, memory_usage and
-- disk_usage in bytes, disk and network byte counters cumulative.
-- Each row id is derived from its VM or node and its slot, so applying this
-- file again inserts nothing; clean.sql removes these rows with their VMs and
-- nodes.

-- VM metrics: one sample per hour for the last 24 hours
INSERT INTO vm_metrics (id, vm_id, cpu_usage, memory_usage, memory_percent, disk_read_bytes, disk_write_bytes, network_rx_bytes, network_tx_bytes, timestamp)
SELECT
    md5('seed:vm_metrics:hourly:' || vm.id || ':' || slot)::uuid,
    vm.id,
    (20 + RANDOM() * 60)::NUMERIC(5,2),                                          -- CPU 20-80%
    ((vm.memory_mb * (0.3 + RANDOM() * 0.5))::BIGINT) * 1048576,                -- 30-80% of allocated memory, bytes
    (30 + RANDOM() * 50)::NUMERIC(5,2),
    (RANDOM() * 1000000)::BIGINT,
    (RANDOM() * 500000)::BIGINT,
    (RANDOM() * 10000000)::BIGINT,
    (RANDOM() * 5000000)::BIGINT,
    NOW() - INTERVAL '1 hour' * slot
FROM vms vm
CROSS JOIN generate_series(0, 23) AS slot
WHERE vm.state = 'running'
  AND vm.id IN ('91eebc99-9c0b-4ef8-bb6d-6bb9bd380c01', '92eebc99-9c0b-4ef8-bb6d-6bb9bd380c02',
                '93eebc99-9c0b-4ef8-bb6d-6bb9bd380c03', '94eebc99-9c0b-4ef8-bb6d-6bb9bd380c04',
                '99eebc99-9c0b-4ef8-bb6d-6bb9bd380c09', '9aeebc99-9c0b-4ef8-bb6d-6bb9bd380c10')
ON CONFLICT (id) DO NOTHING;

-- VM metrics: one sample every 5 minutes for the last hour on the web servers
INSERT INTO vm_metrics (id, vm_id, cpu_usage, memory_usage, memory_percent, disk_read_bytes, disk_write_bytes, network_rx_bytes, network_tx_bytes, timestamp)
SELECT
    md5('seed:vm_metrics:5min:' || vm.id || ':' || slot)::uuid,
    vm.id,
    (30 + RANDOM() * 40)::NUMERIC(5,2),                                          -- CPU 30-70%
    ((vm.memory_mb * (0.4 + RANDOM() * 0.3))::BIGINT) * 1048576,                -- 40-70% of allocated memory, bytes
    (40 + RANDOM() * 30)::NUMERIC(5,2),
    (RANDOM() * 500000)::BIGINT,
    (RANDOM() * 250000)::BIGINT,
    (RANDOM() * 5000000)::BIGINT,
    (RANDOM() * 2500000)::BIGINT,
    NOW() - INTERVAL '5 minutes' * slot
FROM vms vm
CROSS JOIN generate_series(0, 11) AS slot
WHERE vm.id IN ('91eebc99-9c0b-4ef8-bb6d-6bb9bd380c01', '92eebc99-9c0b-4ef8-bb6d-6bb9bd380c02')
ON CONFLICT (id) DO NOTHING;

-- Node metrics: one sample per hour for the last 24 hours on the online nodes
INSERT INTO node_metrics (id, node_id, cpu_usage, memory_usage, memory_percent, disk_usage, disk_percent, network_rx_bytes, network_tx_bytes, load_average, timestamp)
SELECT
    md5('seed:node_metrics:hourly:' || n.id || ':' || slot)::uuid,
    n.id::text,
    (15 + RANDOM() * 50)::NUMERIC(5,2),                                          -- CPU 15-65%
    ((n.memory_mb * (0.2 + RANDOM() * 0.4))::BIGINT) * 1048576,                 -- 20-60% of memory, bytes
    (20 + RANDOM() * 40)::NUMERIC(5,2),
    ((n.disk_gb * (0.3 + RANDOM() * 0.3))::BIGINT) * 1073741824,                -- 30-60% of disk, bytes
    (30 + RANDOM() * 30)::NUMERIC(5,2),
    (RANDOM() * 100000000)::BIGINT,
    (RANDOM() * 50000000)::BIGINT,
    ARRAY[(RANDOM() * 4)::NUMERIC(5,2), (RANDOM() * 3)::NUMERIC(5,2), (RANDOM() * 2)::NUMERIC(5,2)],
    NOW() - INTERVAL '1 hour' * slot
FROM nodes n
CROSS JOIN generate_series(0, 23) AS slot
WHERE n.status = 'online'
  AND n.id IN ('f1eebc99-9c0b-4ef8-bb6d-6bb9bd380b01', 'f2eebc99-9c0b-4ef8-bb6d-6bb9bd380b02',
               'f3eebc99-9c0b-4ef8-bb6d-6bb9bd380b03', 'f4eebc99-9c0b-4ef8-bb6d-6bb9bd380b04',
               'f5eebc99-9c0b-4ef8-bb6d-6bb9bd380b05', 'f8eebc99-9c0b-4ef8-bb6d-6bb9bd380b08',
               'f9eebc99-9c0b-4ef8-bb6d-6bb9bd380b09')
ON CONFLICT (id) DO NOTHING;

-- High-load node samples for alert testing
INSERT INTO node_metrics (id, node_id, cpu_usage, memory_usage, memory_percent, disk_usage, disk_percent, network_rx_bytes, network_tx_bytes, load_average, timestamp) VALUES
    (md5('seed:node_metrics:high:1')::uuid, 'f1eebc99-9c0b-4ef8-bb6d-6bb9bd380b01', 85.5, 125829120000, 91.5, 1932735283200, 90.0, 900000000, 450000000, ARRAY[8.5, 7.2, 6.8], NOW() - INTERVAL '10 minutes'),
    (md5('seed:node_metrics:high:2')::uuid, 'f1eebc99-9c0b-4ef8-bb6d-6bb9bd380b01', 92.3, 131072000000, 95.3, 2040109465600, 95.0, 950000000, 475000000, ARRAY[9.2, 8.5, 7.5], NOW() - INTERVAL '5 minutes'),
    (md5('seed:node_metrics:high:3')::uuid, 'f3eebc99-9c0b-4ef8-bb6d-6bb9bd380b03', 88.7, 256901120000, 93.5, 3972844748800, 92.5, 800000000, 400000000, ARRAY[12.5, 10.2, 9.8], NOW() - INTERVAL '15 minutes')
ON CONFLICT (id) DO NOTHING;
