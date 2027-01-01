# vm

VM types, the `VMDriver` interface, the driver implementations and the
`VMManager` that owns guest lifecycle, migration and the backup/snapshot
helpers the api-server links.

## Used by the product

The untagged files are the server path. `backend/cmd/api-server` and the
node agent (`backend/core/cmd/novacron`) import this package; the api-server
reaches `VMManager` for create, start, stop, delete, migration, live and
block migration, and the guest-paused `qemu-img` disk copies behind
`POST /api/vms/{id}/backups`.

- `driver_factory.go` — picks a driver per `VMType` (KVM, container,
  containerd, process). KVM is the production driver.
- `driver_kvm.go`, `driver_kvm_migrate.go`, `driver_kvm_network.go`,
  `driver_kvm_enhanced.go` — the KVM path: QEMU launch, block migration,
  guest networking, and PCI/GPU passthrough of the devices a VM names
  (`VMConfig.PCIPassthroughDevices`), limited to `NOVACRON_PCI_ALLOWLIST`.
- `driver_process.go` and its limits/watchdog files — native commands, with
  the optional bubblewrap sandbox (`NOVACRON_PROCESS_SANDBOX=bwrap`).
- `vm_manager.go` — guest registry, placement, `MigrateVM`.
- `vm_migration.go`, `vm_migration_types.go`, `migration_errors.go`,
  `migration_ports.go`, `migration_uri.go` — the migration contract the
  server accepts (`tcp:` URIs only, target must be a registered peer).
- `disk_image_source.go`, `restart_supervisor.go`, `vm_events.go`,
  `vm_metrics.go`, `vm_operations.go`, `vm_request_contract.go`,
  `vm_scheduler.go`, `vm_types_minimal.go` — image resolution, crash
  restarts, guest events, metrics, and the request/response types.

## Library code not wired into any binary

Two feature cohorts are behind build tags that no **product** build or
deployment target enables — no Makefile target, Dockerfile, compose file or
deploy script passes them, and the only things that build them are the
test-only gate `scripts/check-build-tags.sh` and its baseline
`scripts/build-tag-baseline.txt` (`grep -rn novacron_vm_advanced_migration
Makefile .github docker deploy scripts` returns exactly those two files).
They are therefore not compiled into anything the project ships:

- `novacron_vm_advanced_migration` — `live_migration.go`,
  `vm_migration_execution.go`, `wan_optimizer.go`,
  `wan_migration_optimizer.go`, `wan_migration_delta_sync.go`,
  `ebpf_capability.go`, `ebpf_migration_filter.go`,
  `predictive_prefetching_api.go`, `demo_predictive_prefetching.go`.
- `novacron_vm_distribution` — `predictive_prefetching.go`,
  `memory_state_distribution.go`, `vm_state_sharding.go`,
  `vm_state_sharding_helpers.go`, `distributed_state_coordinator.go`.

**Neither cohort compiles.** `go build -tags novacron_vm_advanced_migration
./...` and `go build -tags novacron_vm_distribution ./...` both fail, for
reasons that are not local typos: 64 diagnostics for the first cohort on its
own, 186 for the second on its own, and 247 when both tags are enabled in
one invocation (the sets overlap, so the combined run is not their sum).

- They redeclare types the untagged code already owns (`MigrationMetrics`,
  `MigrationStrategy`, `MigrationType`, `PredictiveCache`, `AccessPattern`,
  `StateConflict`, `MemoryDistributionMetrics`, `AccessPredictions`,
  `InvalidationMessage`, `UpdateMessage`) and, in
  `memory_state_distribution.go`, declare some of them twice in the same
  file.
- They reference identifiers that exist nowhere in the repository
  (`federation`, `grpc`, `http`, `MigrationOptions` in this package) and
  types from the *other* cohort (`PredictivePrefetchingEngine` lives in the
  `novacron_vm_distribution` file), so neither cohort builds alone or
  together.
- They are internally inconsistent with the types they call
  (`sync/atomic.Int64` used as a counter with `.Inc()`, `*WANMigrationDeltaSync`
  declared as a pointer to an interface, duplicated methods).

There are no tests for either cohort, and no product path uses them. They
are abandoned drafts, kept here only so the history is not lost; they are
not a supported build configuration and must not be enabled without first
rewriting them against the untagged types.

`scripts/check-build-tags.sh` compiles every tag the project claims to
support and, for these two, compares the **full** normalized diagnostic set
against the baseline in `scripts/build-tag-baseline.txt` — 64 diagnostics for
`novacron_vm_advanced_migration`, 186 for `novacron_vm_distribution`, and 247
for the two compiled together (a third, distinct invocation: a type that only
collides when both cohorts are present is invisible to the single-cohort
runs). A diagnostic that appears or disappears is drift and fails the gate,
so a new tag-specific regression cannot hide behind the known errors, and the
known errors cannot quietly disappear either. A build that fails without Go
compile diagnostics (a tool or dependency error) is reported as such, not as
the documented state.
