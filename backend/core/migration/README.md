# migration (library, not wired into the server)

No NovaCron binary imports this package. Live migration in the product is
`vm.VMManager.MigrateVM`, which drives QEMU's own migration between fabric
nodes from `backend/cmd/api-server`.

`LiveMigrationOrchestrator` models a pre-copy/post-copy migration with WAN
optimisation, monitoring and rollback, sending memory and disk through the
DWCP adapter (`orchestrator_dwcp.go`, see `network/dwcp/README.md`). It does
not read a real guest:

- VM size, memory (4 GB), disk (10 GB), CPU state and dirty-page rates are
  placeholders (`orchestrator.go`, `orchestrator_dwcp.go`).
- `rollback.go` writes a placeholder file instead of a QEMU/libvirt snapshot.
- `wan_optimizer.go` uses placeholder link figures.
- `migration_ai_fallback.go`: heuristic estimates used when the AI engine is
  unavailable. The AI engine serves no migration model, so
  `HTTPMigrationAIProvider` always reports the capability as unsupported and
  `SafeMigrationAIProvider` falls back (`migration_ai_http_provider_test.go`).

The orchestrator's `SuccessRateTarget`, `MaxDowntime` and transfer-rate
fields are configuration targets, not measured results.
