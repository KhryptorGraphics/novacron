# monitoring (library, not wired into the server)

Neither the api-server nor the hypervisor agent imports this package or its
subpackages. The server's own monitoring routes, alert store and host alerts
live in `backend/cmd/api-server` (`realtime_events.go`, `host_alerts.go`).

## What it contains

| Path | What it does | Real vs simulated |
|---|---|---|
| `metric.go`, `metric_aggregator.go`, `alert.go`, `notification.go`, `monitoring_system.go`, `unified.go` | In-memory metric registry, aggregation, threshold alerts, email (SMTP) and webhook notification channels. | Real logic, unit-tested; nothing persists metrics. |
| `collectors.go`, `distributed_metric_collector.go` | Collectors for the Go runtime (memory, goroutines, CPUs) and a fan-in over several collectors. | Runtime figures are real; there are no host /proc or hypervisor collectors here. |
| `vm_telemetry_collector.go` | Polls a `VMManager` interface for per-VM CPU, memory, disk and network figures. | Real only with a real `VMManager`. |
| `kvm_vm_manager.go` | libvirt-backed `VMManager`. | `newLibvirtConnection` returns "not implemented"; it cannot run. |
| `mock_vm_manager.go` | `VMManager` that generates random figures. | Simulated; for tests and demos only. |
| `analytics_engine.go`, `production_metrics.go` | Trend analysis and a Prometheus-style metrics set. | Operates on whatever metrics are fed in. |
| `prometheus/` | Prometheus exporter and remote integration. | Some exporter values are fixed placeholders (`exporters.go`). |
| `tracing/` | OpenTelemetry tracer setup (Jaeger, OTLP HTTP, stdout exporters). | Real SDK wiring; needs a collector to send to. |
| `ml_anomaly/` | Anomaly detection over metric series. | Statistical detectors work; the LSTM and seasonal-decomposition models are placeholders and performance metrics are mocked (`detector.go`). |
| `dashboard/` | Dashboard definitions and a query engine over the metric registry. | In-memory only; no UI serves it. |

No throughput, latency or detection-accuracy figure has been measured for
this package outside its unit tests.
