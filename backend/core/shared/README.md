# shared (not wired into the server)

`interfaces.go` declares a `FederationManager` interface and cluster types
meant to let `vm` and `federation` reference each other without an import
cycle. Only `federation` imports it, so like `federation` it is not linked
into any NovaCron binary.
