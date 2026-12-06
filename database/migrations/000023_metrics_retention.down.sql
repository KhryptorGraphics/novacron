-- Migration: metrics_retention
-- Created: 2026-12-05
-- Direction: DOWN
-- Description: Restores node_metrics.node_id as a UUID foreign key to
-- nodes(id) and drops the retention indexes and column comments. Samples
-- recorded under a cluster node id that is not a row of nodes cannot be
-- represented in the old schema and are deleted.

DROP INDEX IF EXISTS idx_node_metrics_timestamp;
DROP INDEX IF EXISTS idx_vm_metrics_timestamp;

DELETE FROM node_metrics m
WHERE NOT EXISTS (SELECT 1 FROM nodes n WHERE n.id::text = m.node_id);

ALTER TABLE node_metrics ALTER COLUMN node_id TYPE UUID USING node_id::uuid;
ALTER TABLE node_metrics ADD CONSTRAINT node_metrics_node_id_fkey
    FOREIGN KEY (node_id) REFERENCES nodes(id) ON DELETE CASCADE;

COMMENT ON COLUMN node_metrics.node_id IS NULL;
COMMENT ON COLUMN node_metrics.cpu_usage IS NULL;
COMMENT ON COLUMN node_metrics.memory_usage IS NULL;
COMMENT ON COLUMN node_metrics.disk_usage IS NULL;
COMMENT ON COLUMN node_metrics.network_rx_bytes IS NULL;
COMMENT ON COLUMN node_metrics.network_tx_bytes IS NULL;
COMMENT ON COLUMN node_metrics.load_average IS NULL;
COMMENT ON COLUMN vm_metrics.cpu_usage IS NULL;
COMMENT ON COLUMN vm_metrics.memory_usage IS NULL;
COMMENT ON COLUMN vm_metrics.memory_percent IS NULL;
COMMENT ON COLUMN vm_metrics.disk_read_bytes IS NULL;
COMMENT ON COLUMN vm_metrics.disk_write_bytes IS NULL;
