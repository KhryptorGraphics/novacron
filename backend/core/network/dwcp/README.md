# DWCP (library, not wired into the server)

`network/dwcp` and everything below it, including `v3/`, is a Go library in
the `backend/core` module. Neither the api-server (`backend/cmd/api-server`)
nor the hypervisor agent (`backend/core/cmd/novacron`) imports it:
`go list -deps ./backend/cmd/api-server` lists no `network/dwcp` package.
Live migration in the product uses QEMU's own migration stream between
fabric nodes, not DWCP. Nothing here has been run between real nodes, and no
throughput, compression-ratio or accuracy figure has been measured for it.

The packages compile and their unit tests run in-process (`go test
./network/dwcp/...` from `backend/core`).

## What does real work

| Package | What it does |
|---|---|
| `transport` (`multi_stream_tcp.go`), `v3/transport` | Multi-stream TCP transfer over real sockets with BBR-style pacing state. |
| `transport/rdma` | RDMA through libibverbs when built with cgo on Linux and the headers are installed; otherwise stub types that return errors. Needs RDMA hardware to do anything. |
| `compression`, `v3/encoding` | zstd delta encoding with trained dictionaries and baseline tracking; the compression selector is rule-based (size, entropy, recorded ratios). |
| `sync/crdt`, `sync` | CRDT types (counters, sets, maps, registers, lists), vector clocks and anti-entropy merge over a caller-supplied `Transport` interface (no network implementation ships). Gossip updates for keys not yet present are rejected because CRDT creation from a gossip message is not implemented. |
| `resilience` | Circuit breaker, retry with jitter, rate limiter, bulkhead, timeouts, error budgets, and fault injectors (`chaos.go`) for tests. |
| `loadbalancing` | Geographic server pool, TCP-connect health checks, session affinity. |
| `optimization`, `optimization/lockfree`, `optimization/simd` | Buffer pools, batch processing, lock-free queue/ring/stack, amd64 assembly for checksum and XOR with generic fallbacks. CPU/heap profiling runs only with `NOVACRON_PPROF=1`. |
| `onnxinfer` | Runs single-input float32 ONNX models through ONNX Runtime (cgo; set `NOVACRON_ONNXRUNTIME_LIB` to `libonnxruntime.so` 1.31 or newer: the Go bindings use C API version 31 and an older library reports `ErrUnavailable`). Without cgo it returns an error. Test models live in `onnxinfer/testdata`. |
| `metrics` | Prometheus collectors and an HTTP `/metrics` exporter. |
| `security` | TLS configuration and certificate management, AES-GCM helpers. `acme_integration.go` does not decode PEM properly (see its comment) and `vault_integration.go` needs a Vault server. |
| `prediction` (`data_collector.go`) | Samples latency (median TCP connect time to configured `host:port` targets), connect-failure ratio and, when `SetBandwidthURL` is set, download throughput. Without a bandwidth URL bandwidth is recorded as 0. |

## What is simulated or incomplete

| Package | Status |
|---|---|
| `prediction`, `v3/prediction` | The LSTM predictor needs an ONNX model file; none ships (`prediction/models/model_metadata.json` is a schema, not a trained model). See `prediction/training/README.md`. |
| `partition`, `v3/partition` | The DQN agent trains against `EnvironmentSimulator` (synthetic rewards) and ships no weights; `v3/partition/dqn_adapter.go` is a hand-written scoring heuristic standing in for a trained network. |
| `monitoring` | Anomaly detectors (isolation forest, z-score, seasonal ESD, LSTM autoencoder) work on supplied metric vectors; the default ONNX paths name files that do not exist, `network_telemetry.go` returns a constant, and the Python models in `monitoring/models` were trained on synthetic data (`monitoring/training/README.md`). |
| `consensus` | Raft, Paxos, EPaxos, eventual and hybrid engines run in one process; peer messages are simulated, there is no transport. |
| `v3/consensus`, `v3/consensus/{bullshark,probft,tpbft}` | In-process algorithms; `tpbft` request execution and broadcast are placeholders. |
| `multiregion` | Topology, routing and traffic-engineering logic; path probes, tunnel handshakes and transmissions are simulated. |
| `conflict` | Detection and merge strategies work; semantic and invariant analysis are not implemented and abstain. |
| `upgrade` | Feature flags work; `mode_detector.go` latency/bandwidth measurements are fixed placeholder values. |
| `v3/optimization` | `benchmarks.go` times simulated work (sleeps and random numbers), not DWCP code; `cpu_optimizer.go` contexts are placeholders. |
| `v3/monitoring` | Metric and dashboard plumbing; CPU sampling is a placeholder. |
| `health`, `lifecycle`, `hybrid`, `observability`, `v3/integration`, `v3/security`, `v3/sync` | Bookkeeping and state machines exercised by unit tests only; `lifecycle/examples.go` uses simulated components. |
| root package (`dwcp_manager.go`, `federation_adapter*.go`, `migration_adapter.go`) | Wires the components above together; federation state export returns a placeholder and its compression step is a pass-through. |
| `testing` | WAN emulation harness: `tc_controller.go` shells out to `tc` and needs root; `network_simulator.go` and the scenarios are synthetic. |

## Training scripts

`compression/training`, `prediction/training`, `monitoring/training` and
`partition/training` hold experimental Python trainers. No dataset ships with
the repository; each README states what input the scripts need.
