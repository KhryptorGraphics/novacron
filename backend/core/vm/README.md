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
