-- Seed VMs
-- Development and test virtual machines with their snapshots, volumes and
-- network interfaces. Id patterns (clean.sql removes exactly these rows):
--   vms                 9<n>eebc99-9c0b-4ef8-bb6d-6bb9bd380c<nn>
--   snapshots           5<n>eebc99-9c0b-4ef8-bb6d-6bb9bd380d0<n>
--   storage_volumes     6<n>eebc99-9c0b-4ef8-bb6d-6bb9bd380e0<n>
--   network_interfaces  7<n>eebc99-9c0b-4ef8-bb6d-6bb9bd380f0<n>
-- vms.node_id is a cluster node id string (000009); the seeds use the text of
-- the seeded nodes' ids. Safe to apply more than once.

INSERT INTO vms (id, name, node_id, state, cpu_cores, memory_mb, disk_gb, os_type, os_version, owner_id, organization_id, network_config, metadata) VALUES
    -- Production VMs
    ('91eebc99-9c0b-4ef8-bb6d-6bb9bd380c01', 'web-server-01', 'f1eebc99-9c0b-4ef8-bb6d-6bb9bd380b01', 'running', 4, 8192, 100, 'linux', 'Ubuntu 22.04', 'a1eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', 'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', '{"ip": "192.168.1.10", "gateway": "192.168.1.1", "dns": ["8.8.8.8", "8.8.4.4"]}', '{"purpose": "web server", "environment": "production"}'),
    ('92eebc99-9c0b-4ef8-bb6d-6bb9bd380c02', 'web-server-02', 'f2eebc99-9c0b-4ef8-bb6d-6bb9bd380b02', 'running', 4, 8192, 100, 'linux', 'Ubuntu 22.04', 'a1eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', 'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', '{"ip": "192.168.1.11", "gateway": "192.168.1.1", "dns": ["8.8.8.8", "8.8.4.4"]}', '{"purpose": "web server", "environment": "production"}'),
    ('93eebc99-9c0b-4ef8-bb6d-6bb9bd380c03', 'database-01', 'f3eebc99-9c0b-4ef8-bb6d-6bb9bd380b03', 'running', 8, 32768, 500, 'linux', 'Ubuntu 22.04', 'b1eebc99-9c0b-4ef8-bb6d-6bb9bd380a13', 'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', '{"ip": "192.168.1.20", "gateway": "192.168.1.1", "dns": ["8.8.8.8", "8.8.4.4"]}', '{"purpose": "database", "environment": "production", "database": "postgresql"}'),

    -- Development VMs
    ('94eebc99-9c0b-4ef8-bb6d-6bb9bd380c04', 'dev-app-01', 'f4eebc99-9c0b-4ef8-bb6d-6bb9bd380b04', 'running', 2, 4096, 50, 'linux', 'Ubuntu 20.04', 'b2eebc99-9c0b-4ef8-bb6d-6bb9bd380a14', 'b0eebc99-9c0b-4ef8-bb6d-6bb9bd380a12', '{"ip": "192.168.2.10", "gateway": "192.168.2.1", "dns": ["8.8.8.8"]}', '{"purpose": "development", "environment": "dev"}'),
    ('95eebc99-9c0b-4ef8-bb6d-6bb9bd380c05', 'dev-app-02', 'f4eebc99-9c0b-4ef8-bb6d-6bb9bd380b04', 'stopped', 2, 4096, 50, 'linux', 'CentOS 8', 'b2eebc99-9c0b-4ef8-bb6d-6bb9bd380a14', 'b0eebc99-9c0b-4ef8-bb6d-6bb9bd380a12', '{"ip": "192.168.2.11", "gateway": "192.168.2.1", "dns": ["8.8.8.8"]}', '{"purpose": "development", "environment": "dev"}'),

    -- Test VMs with various states
    ('96eebc99-9c0b-4ef8-bb6d-6bb9bd380c06', 'test-vm-01', 'f5eebc99-9c0b-4ef8-bb6d-6bb9bd380b05', 'paused', 1, 2048, 25, 'linux', 'Alpine Linux', 'c1eebc99-9c0b-4ef8-bb6d-6bb9bd380a15', 'c0eebc99-9c0b-4ef8-bb6d-6bb9bd380a13', '{"ip": "192.168.3.10", "gateway": "192.168.3.1"}', '{"purpose": "testing", "environment": "test"}'),
    ('97eebc99-9c0b-4ef8-bb6d-6bb9bd380c07', 'migration-test', 'f1eebc99-9c0b-4ef8-bb6d-6bb9bd380b01', 'migrating', 2, 4096, 50, 'windows', 'Windows Server 2019', 'c2eebc99-9c0b-4ef8-bb6d-6bb9bd380a16', 'd0eebc99-9c0b-4ef8-bb6d-6bb9bd380a14', '{"ip": "192.168.1.30", "gateway": "192.168.1.1"}', '{"purpose": "migration test", "environment": "test"}'),
    ('98eebc99-9c0b-4ef8-bb6d-6bb9bd380c08', 'error-vm', 'f6eebc99-9c0b-4ef8-bb6d-6bb9bd380b06', 'error', 1, 1024, 20, 'linux', 'Debian 11', 'd1eebc99-9c0b-4ef8-bb6d-6bb9bd380a17', 'e0eebc99-9c0b-4ef8-bb6d-6bb9bd380a15', '{"ip": "192.168.4.10"}', '{"purpose": "error testing", "error": "disk failure"}'),

    -- Edge VMs
    ('99eebc99-9c0b-4ef8-bb6d-6bb9bd380c09', 'edge-app-01', 'f8eebc99-9c0b-4ef8-bb6d-6bb9bd380b08', 'running', 1, 1024, 10, 'linux', 'Alpine Linux', 'a1eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', 'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', '{"ip": "192.168.5.10"}', '{"purpose": "edge computing", "environment": "edge"}'),
    ('9aeebc99-9c0b-4ef8-bb6d-6bb9bd380c10', 'edge-app-02', 'f9eebc99-9c0b-4ef8-bb6d-6bb9bd380b09', 'running', 1, 1024, 10, 'linux', 'Alpine Linux', 'a1eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', 'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', '{"ip": "192.168.5.11"}', '{"purpose": "edge computing", "environment": "edge"}')
ON CONFLICT (id) DO NOTHING;

-- Snapshots
INSERT INTO snapshots (id, vm_id, name, description, size_bytes, state) VALUES
    ('51eebc99-9c0b-4ef8-bb6d-6bb9bd380d01', '91eebc99-9c0b-4ef8-bb6d-6bb9bd380c01', 'web-server-01-backup', 'Weekly backup', 10737418240, 'available'),
    ('52eebc99-9c0b-4ef8-bb6d-6bb9bd380d02', '93eebc99-9c0b-4ef8-bb6d-6bb9bd380c03', 'database-01-before-upgrade', 'Before PostgreSQL upgrade', 53687091200, 'available'),
    ('53eebc99-9c0b-4ef8-bb6d-6bb9bd380d03', '94eebc99-9c0b-4ef8-bb6d-6bb9bd380c04', 'dev-app-01-snapshot', 'Development snapshot', 5368709120, 'creating')
ON CONFLICT (id) DO NOTHING;

-- Storage volumes
INSERT INTO storage_volumes (id, name, node_id, vm_id, size_gb, used_gb, path, type, encrypted) VALUES
    ('61eebc99-9c0b-4ef8-bb6d-6bb9bd380e01', 'web-data', 'f1eebc99-9c0b-4ef8-bb6d-6bb9bd380b01', '91eebc99-9c0b-4ef8-bb6d-6bb9bd380c01', 100, 45, '/storage/volumes/web-data', 'ssd', false),
    ('62eebc99-9c0b-4ef8-bb6d-6bb9bd380e02', 'db-data', 'f3eebc99-9c0b-4ef8-bb6d-6bb9bd380b03', '93eebc99-9c0b-4ef8-bb6d-6bb9bd380c03', 500, 250, '/storage/volumes/db-data', 'ssd', true),
    ('63eebc99-9c0b-4ef8-bb6d-6bb9bd380e03', 'backup-volume', 'f2eebc99-9c0b-4ef8-bb6d-6bb9bd380b02', NULL, 1000, 600, '/storage/volumes/backups', 'hdd', true)
ON CONFLICT (id) DO NOTHING;

-- Network interfaces
INSERT INTO network_interfaces (id, vm_id, name, mac_address, ip_address, subnet_mask, gateway, vlan_id, bridge_name) VALUES
    ('71eebc99-9c0b-4ef8-bb6d-6bb9bd380f01', '91eebc99-9c0b-4ef8-bb6d-6bb9bd380c01', 'eth0', '52:54:00:12:34:56', '192.168.1.10', '255.255.255.0', '192.168.1.1', 100, 'br0'),
    ('72eebc99-9c0b-4ef8-bb6d-6bb9bd380f02', '92eebc99-9c0b-4ef8-bb6d-6bb9bd380c02', 'eth0', '52:54:00:12:34:57', '192.168.1.11', '255.255.255.0', '192.168.1.1', 100, 'br0'),
    ('73eebc99-9c0b-4ef8-bb6d-6bb9bd380f03', '93eebc99-9c0b-4ef8-bb6d-6bb9bd380c03', 'eth0', '52:54:00:12:34:58', '192.168.1.20', '255.255.255.0', '192.168.1.1', 100, 'br0')
ON CONFLICT (id) DO NOTHING;
