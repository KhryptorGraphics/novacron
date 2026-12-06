-- Migration: cluster_nodes_drain
-- Created: 2026-09-22
-- Direction: DOWN
-- Description: Drops cluster_nodes. The up migration creates the table (it did
-- not exist before 000013), so reverting it removes the table. Downs run in
-- reverse order, so any later migration that added columns to cluster_nodes
-- has already been reverted when this runs.

DROP TABLE IF EXISTS cluster_nodes;
