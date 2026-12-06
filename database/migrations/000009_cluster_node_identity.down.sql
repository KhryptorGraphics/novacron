-- Migration: cluster_node_identity
-- Created: 2026-09-20
-- Direction: DOWN
-- Description: Restores vms.node_id and migrations.{source,target}_node_id as
-- UUID foreign keys to nodes(id). A cluster node id string (NOVACRON_NODE_ID,
-- e.g. 'local') that is not the id of a nodes row cannot be represented in the
-- old schema; such references become NULL, which the old foreign keys allow.

UPDATE migrations SET target_node_id = NULL
WHERE target_node_id IS NOT NULL
  AND NOT EXISTS (SELECT 1 FROM nodes n WHERE n.id::text = migrations.target_node_id);
UPDATE migrations SET source_node_id = NULL
WHERE source_node_id IS NOT NULL
  AND NOT EXISTS (SELECT 1 FROM nodes n WHERE n.id::text = migrations.source_node_id);
ALTER TABLE migrations ALTER COLUMN target_node_id TYPE UUID USING target_node_id::uuid;
ALTER TABLE migrations ALTER COLUMN source_node_id TYPE UUID USING source_node_id::uuid;
ALTER TABLE migrations ADD CONSTRAINT migrations_target_node_id_fkey FOREIGN KEY (target_node_id) REFERENCES nodes(id);
ALTER TABLE migrations ADD CONSTRAINT migrations_source_node_id_fkey FOREIGN KEY (source_node_id) REFERENCES nodes(id);

ALTER TABLE vms DROP COLUMN IF EXISTS requested_owner_id;
UPDATE vms SET node_id = NULL
WHERE node_id IS NOT NULL
  AND NOT EXISTS (SELECT 1 FROM nodes n WHERE n.id::text = vms.node_id);
ALTER TABLE vms ALTER COLUMN node_id TYPE UUID USING node_id::uuid;
ALTER TABLE vms ADD CONSTRAINT vms_node_id_fkey FOREIGN KEY (node_id) REFERENCES nodes(id) ON DELETE SET NULL;
COMMENT ON COLUMN vms.node_id IS NULL;
