# federation (library, not wired into the server)

No NovaCron binary imports `federation` or its subpackages; the product runs
a single fabric of nodes managed by `backend/cmd/api-server`, with no
cluster-to-cluster federation. The code compiles and part of it has unit
tests (`manager_test.go`, `cross_cluster_components_v3_test.go`,
`dwcp_integration_test.go`, `state/`). It has never connected two clusters.

| Path | What it does | Real vs simulated |
|---|---|---|
| `federation_manager.go`, `manager.go`, `registry.go`, `types.go`, `federation_config.go` | Cluster registry, federation modes, policies, resource pools. | In-memory bookkeeping; peer health checking is a placeholder and node discovery only keeps a list. |
| `consensus.go` | Raft-style leader election for federation state. | Peer RPCs are simulated with random sleeps; no network transport. |
| `health.go` | Cluster health monitoring. | Latency and health probes are simulated. |
| `cross_cluster_components.go`, `cross_cluster_components_v3.go` | Cross-cluster messaging, migration jobs, resource sharing, DWCP v3 adapter. | Message sending, migration status and resource balancing are placeholders. |
| `resource_pool.go` | Federated resource pools. | Admission always succeeds; rebalancing returns no migrations. |
| `backup_integration.go`, `regional_baseline_cache.go` | Backup task coordination and a cache of compression baselines per region. | In-memory only. |
| `controller/` | Global federation controller (region placement, failover). | Scoring, AZ capacity, live migration, DNS updates and failover redistribution are TODOs. |
| `monitoring/` | Multi-region SLA monitoring. | Region metrics are dummy data; SLA compliance is evaluated per sample (100% or 0%). |
| `routing/` | Global request routing. | GeoIP lookup and multi-hop routing are not implemented (defaults are logged). |
| `state/` | Versioned replicated state store. | Real logic with tests; replication is in-process. |
| `multicloud/`, `multicloud/providers/` | Cloud-provider abstraction for federation. | The AWS provider returns mock VMs and most calls answer "not implemented"; it makes no compliance claim. |
| `compression/dictionaries/` | Empty placeholder directory for zstd dictionaries. | No dictionaries ship. |
