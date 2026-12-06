-- Migration: metrics_retention
-- Created: 2026-12-05
-- Direction: UP
-- Description: Makes the metric tables the store the api-server's collector
-- (backend/pkg/services/monitoring_service.go) writes every 30 s, and gives
-- them the index its retention sweep deletes by.
--
-- node_metrics holds one row per sample of this host. Hosts are identified by
-- the cluster node id string (NOVACRON_NODE_ID, as vms.node_id since 000009),
-- not by a row of the legacy nodes table, so the column becomes TEXT and its
-- foreign key to nodes(id) goes.
--
-- Both tables grow by one row per sample forever unless pruned. The collector
-- deletes rows older than NOVACRON_METRICS_RETENTION (default 7 days) once an
-- hour; the timestamp indexes make that delete an index range scan instead of
-- a sequential scan of the whole table. The existing (vm_id/node_id,
-- timestamp DESC) indexes cannot serve a predicate on timestamp alone.

ALTER TABLE node_metrics DROP CONSTRAINT IF EXISTS node_metrics_node_id_fkey;
ALTER TABLE node_metrics ALTER COLUMN node_id TYPE TEXT USING node_id::text;

CREATE INDEX IF NOT EXISTS idx_vm_metrics_timestamp ON vm_metrics (timestamp);
CREATE INDEX IF NOT EXISTS idx_node_metrics_timestamp ON node_metrics (timestamp);

COMMENT ON COLUMN node_metrics.node_id IS 'Cluster node id (NOVACRON_NODE_ID) of the host sampled; not a nodes(id) UUID.';
COMMENT ON COLUMN node_metrics.cpu_usage IS 'Percent of all host CPUs busy since the previous sample (0-100); NULL on the first sample after start.';
COMMENT ON COLUMN node_metrics.memory_usage IS 'Bytes in use: MemTotal - MemAvailable from /proc/meminfo.';
COMMENT ON COLUMN node_metrics.disk_usage IS 'Bytes used on the filesystem holding STORAGE_PATH.';
COMMENT ON COLUMN node_metrics.network_rx_bytes IS 'Cumulative bytes received on all non-loopback interfaces since boot.';
COMMENT ON COLUMN node_metrics.network_tx_bytes IS 'Cumulative bytes sent on all non-loopback interfaces since boot.';
COMMENT ON COLUMN node_metrics.load_average IS '1, 5 and 15 minute load averages from /proc/loadavg.';
COMMENT ON COLUMN vm_metrics.cpu_usage IS 'Percent of the VM''s allocated vCPUs busy since the previous sample (0-100); NULL on the first sample of a process.';
COMMENT ON COLUMN vm_metrics.memory_usage IS 'Resident bytes of the VM''s process tree (qemu or the native command).';
COMMENT ON COLUMN vm_metrics.memory_percent IS 'memory_usage as a percent of the VM''s configured memory.';
COMMENT ON COLUMN vm_metrics.disk_read_bytes IS 'Cumulative bytes the VM''s process tree read from storage; NULL when /proc/<pid>/io is unreadable.';
COMMENT ON COLUMN vm_metrics.disk_write_bytes IS 'Cumulative bytes the VM''s process tree wrote to storage; NULL when /proc/<pid>/io is unreadable.';
