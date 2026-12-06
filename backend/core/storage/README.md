# storage

Volume management for NovaCron nodes.

## Used by the product

`vm` and the hypervisor agent use `StorageManager`, `BaseStorageService` and
the local volume driver (`driver_local.go`, `volume_operations.go`): create,
attach, detach and delete file-backed volumes on the node's disk. The
api-server links the package through `vm`.

## Library code not wired into any binary

`distributed_storage*.go`, `replicator.go`, `http_replicator.go`,
`tiering.go` and `health.go` (sharded/replicated volumes over HTTP between
storage nodes, hot/warm/cold tiering, health checks) compile and have unit
tests, but no server or agent code constructs them. They have not been run
across real nodes.

`compression`, `deduplication` and `encryption` are imported only by
`distributed_storage.go`, so they are compiled into the binaries but never
called on the product path:

- `compression`: gzip, zlib and LZW from the Go standard library, with levels
  1-9. There is no zstd or LZMA here.
- `deduplication`: fixed-size, variable-size and content-defined chunking
  with SHA-256 chunk hashes.
- `encryption`: AES-128/192/256 in GCM or CTR mode with caller-supplied keys.

No compression ratio, deduplication ratio or throughput has been measured for
NovaCron workloads.
