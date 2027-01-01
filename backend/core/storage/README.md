# storage

Volume management for NovaCron nodes.

## Used by the product

The api-server imports this package directly and constructs a `StorageManager`
(`backend/cmd/api-server/main.go`). The GraphQL volume API
(`backend/api/graphql`) is the only product surface over it: `volumes`,
`createVolume`, `changeVolumeTier` and `deleteVolume` for file-backed volumes
under `<storage_path>/volumes`. `StorageManager` keeps its own volume map and writes
the volume files itself — it does not go through the `StorageDriver` registry,
so the local driver (`driver_local.go`) is not on the api-server path.

`StorageManager` implements more than the product exposes. `AttachVolume` and
`DetachVolume` have no caller: no VM driver attaches a volume, so a volume is a
standalone file (`createVolume` refuses `vmId`). `UpdateVolumeTier` only
rewrites the tier label in the volume's metadata; no data moves. Those limits
are deliberate, not unfinished work: the routed storage screen states them —
"Routed storage supports volume listing, creation, deletion, and tier labels.
Volumes are standalone files: they are not attached to VMs, and a tier label
does not move data. Pools, snapshots, volume backups, and performance charts
are intentionally out of scope"
(`frontend/src/components/storage/StorageManagementUI.tsx`).
The node agent (`backend/core/cmd/novacron`) constructs a `StorageManager`
too, but its runtime API exposes no volume routes and the manager is
discarded (`_ = storageManager` in `initializeAPI`).

`BaseStorageService` (`storage.go`) and the local volume driver
(`driver_local.go`) are production code with no production call site: this
package's own unit tests are their only callers, and the driver is registered
in the registry but never instantiated by `CreateDriver` outside tests. The
`vm` package's volume adapter was removed in `464b11b6` — nothing constructed
it, and guest disks are handled by the KVM driver and the api-server's
`vm_backups` path, not by this package.

## Library code not wired into any binary

`distributed_storage*.go`, `replicator.go`, `tiering.go` and `health.go`
(sharded/replicated volumes, hot/warm/cold tiering, health checks) compile and
have unit tests, but no server or agent code constructs them. They have not
been run across real nodes.

`compression`, `deduplication` and `encryption` are imported only by
`distributed_storage.go` and the `backend/examples/storage_efficiency` sample,
so they are compiled into the binaries but never called on the product path:

- `compression`: gzip, zlib and LZW from the Go standard library, with levels
  1-9. There is no zstd or LZMA here.
- `deduplication`: fixed-size, variable-size and content-defined chunking
  with SHA-256 chunk hashes.
- `encryption`: AES-128/192/256 in GCM or CTR mode with caller-supplied keys.

No compression ratio, deduplication ratio or throughput has been measured for
NovaCron workloads.
