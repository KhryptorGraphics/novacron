-- Seed Nodes
-- Development and test compute nodes for the legacy nodes catalog.
-- Ids follow the pattern f<n>eebc99-9c0b-4ef8-bb6d-6bb9bd380b0<n>; clean.sql
-- removes exactly these rows. Safe to apply more than once.

INSERT INTO nodes (id, name, hostname, ip_address, port, status, cpu_cores, memory_mb, disk_gb, hypervisor_type, metadata, last_heartbeat) VALUES
    -- Production nodes
    ('f1eebc99-9c0b-4ef8-bb6d-6bb9bd380b01', 'prod-node-01', 'prod-node-01.novacron.local', '10.0.1.10', 9000, 'online', 32, 131072, 2000, 'kvm', '{"datacenter": "us-east-1", "rack": "A1", "gpu": false}', NOW()),
    ('f2eebc99-9c0b-4ef8-bb6d-6bb9bd380b02', 'prod-node-02', 'prod-node-02.novacron.local', '10.0.1.11', 9000, 'online', 32, 131072, 2000, 'kvm', '{"datacenter": "us-east-1", "rack": "A2", "gpu": false}', NOW()),
    ('f3eebc99-9c0b-4ef8-bb6d-6bb9bd380b03', 'prod-node-03', 'prod-node-03.novacron.local', '10.0.1.12', 9000, 'online', 64, 262144, 4000, 'kvm', '{"datacenter": "us-east-1", "rack": "B1", "gpu": true, "gpu_model": "NVIDIA A100"}', NOW()),

    -- Development nodes
    ('f4eebc99-9c0b-4ef8-bb6d-6bb9bd380b04', 'dev-node-01', 'dev-node-01.novacron.local', '10.0.2.10', 9000, 'online', 16, 65536, 1000, 'kvm', '{"datacenter": "us-west-1", "rack": "D1", "gpu": false}', NOW()),
    ('f5eebc99-9c0b-4ef8-bb6d-6bb9bd380b05', 'dev-node-02', 'dev-node-02.novacron.local', '10.0.2.11', 9000, 'online', 16, 65536, 1000, 'containers', '{"datacenter": "us-west-1", "rack": "D2", "gpu": false}', NOW()),

    -- Test nodes with various states
    ('f6eebc99-9c0b-4ef8-bb6d-6bb9bd380b06', 'test-node-01', 'test-node-01.novacron.local', '10.0.3.10', 9000, 'offline', 8, 32768, 500, 'kvm', '{"datacenter": "eu-central-1", "rack": "T1", "gpu": false}', NOW() - INTERVAL '1 hour'),
    ('f7eebc99-9c0b-4ef8-bb6d-6bb9bd380b07', 'maint-node-01', 'maint-node-01.novacron.local', '10.0.3.11', 9000, 'maintenance', 16, 65536, 1000, 'kvm', '{"datacenter": "eu-central-1", "rack": "T2", "gpu": false, "maintenance_reason": "Hardware upgrade"}', NOW() - INTERVAL '30 minutes'),

    -- Edge nodes
    ('f8eebc99-9c0b-4ef8-bb6d-6bb9bd380b08', 'edge-node-01', 'edge-node-01.novacron.local', '10.0.4.10', 9000, 'online', 4, 16384, 250, 'containers', '{"datacenter": "edge-location-1", "type": "edge", "gpu": false}', NOW()),
    ('f9eebc99-9c0b-4ef8-bb6d-6bb9bd380b09', 'edge-node-02', 'edge-node-02.novacron.local', '10.0.4.11', 9000, 'online', 4, 16384, 250, 'containers', '{"datacenter": "edge-location-2", "type": "edge", "gpu": false}', NOW())
ON CONFLICT (id) DO NOTHING;
